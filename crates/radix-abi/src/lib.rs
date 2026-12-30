//! Compiler-owned names and integer codes for the versioned host ABI.
//!
//! Emitters use individual constants to name host calls and encode operation selectors. The paired
//! row slices expose the same declarations to `radix_module::abi::AbiPayload` and its JSON/Rust
//! renderers; see [payload assembly](../../radix-module/src/abi/mod.rs). This crate does not lower
//! HIR or MIR, define call signatures or runtime struct layouts, implement host operations, or
//! choose which targets are available. A symbol's presence is not proof that a particular host
//! supports it.
//!
//! String and enum families generate constants and rows together, so their values cannot disagree.
//! Rows retain declaration order, not numeric or alphabetical order. Payload assembly preserves
//! that order, which contributes to its fingerprint: append rows rather than reorder existing ones.
//! The symbol uniqueness checks live in the companion `lib_test.rs`; the macros do not enforce
//! uniqueness themselves. Not every export is in the payload: type tags, valor classes, gradient
//! discriminators, and [`TRAP_KIND_ROWS`] are not selected by `AbiPayload::current`.
//!
//! There are no arenas, semantic IDs, or side tables to pass to this crate. Consumers of integer
//! aliases must supply the right code family and a representation supported by their chosen host;
//! aliases are raw integers, not validated Rust enums. Tagged nominal identities must come from the
//! same compiled program as their payloads, not from an unrelated module's definition numbering.
//!
//! The one exception to "no state" is [`clif_host`], the process-wide registration a build that
//! links a CLIF runtime fills so build-time `praefixum` evaluation can run on the Cranelift JIT
//! without a compiler crate linking `runtime/*`; it stores addresses and never calls them.
//!
//! Reading the tables and calling [`diagnostic_symbol_v1`] performs no I/O, allocation, runtime
//! probing, or diagnostic emission. An unlisted diagnostic pair returns `None` without a fallback.
//! Host argument checks, traps, and status handling belong to the caller and runtime, not this
//! table. For the semantic distinction between status failures and terminating traps, see [the
//! shared trap contract](../../radix-runtime-contract/src/trap.rs).
//!
//! # Wire code families
//!
//! - [`FaberRtGenusFieldPolicyV1`] (`u8`) selects mandatory versus defaultable fields during
//!   named-field genus extraction. Missing defaultable fields retain caller-seeded outputs.
//! - [`FaberRtValueKindV1`] (`u32`) describes scalar or pointer-carried cells for collection,
//!   conversion, option, and gradient calls. It is not a semantic `TypeId`; support is per call.
//! - [`FaberRtTrapKindV1`] (`i32`) classifies a terminating [`SYMBOL_TRAP`] call, not a returned
//!   status. Zero is the program-logic class, not success.
//! - [`FaberRtInstansPrecisionV1`] (`u32`) selects seconds through nanoseconds for instant
//!   conversion or retagging. Zero means seconds, not unspecified precision.
//! - [`FaberRtArrayRangeModeV1`] (`u32`) selects a copied array range; modes interpret the two
//!   integer arguments as bounds or a count. None of its declared codes is zero.
//! - [`FaberRtArrayLiftOpV1`] (`u32`) selects a binary or unary elementwise list lift. Codes 15–17
//!   are boolean `AND`, `OR`, and `NOT`; the preceding arithmetic and comparison codes are stable.
//! - [`FaberRtArrayOptionModeV1`] (`u32`) selects optional array access or removal. Missing
//!   elements yield an absent option rather than a successful element; none of its declared codes
//!   is zero.

/// Version of the host contract named by [`ABI_SURFACE_NAME`], independent of the compiler version.
///
/// This is report metadata, not a runtime negotiation or compatibility check.
pub const ABI_VERSION: u32 = 1;

/// Stable surface label reported alongside [`ABI_VERSION`] by the ABI payload renderer.
///
/// This is not a library filename, target name, or guarantee that a host is installed.
pub const ABI_SURFACE_NAME: &str = "faber-rt-v1";

// Emit both importable link names and their introspection rows from one list. Keeping both views
// together prevents an emitter from using a spelling the corresponding row table does not report.
macro_rules! abi_string_family {
    (
        $rows:ident {
            $( $name:ident = $value:literal ),* $(,)?
        }
    ) => {
        $(
            /// Exact, case-sensitive link name for the operation identified by this constant.
            ///
            /// Pass the spelling unchanged to the target's declaration or import machinery. It
            /// specifies a name only: calling convention, argument validity, ownership, and failure
            /// handling must agree with the chosen host. Reading it does not invoke the operation.
            pub const $name: &str = $value;
        )*
        /// Ordered `(Rust constant name, exact link name)` rows for this symbol family.
        ///
        /// Derived from the same declaration list as the individual constants. Entries are borrowed
        /// static strings with no sentinel or terminator row; the slice length is the row count.
        /// Payload assembly selects these rows explicitly, so this is not a host capability list.
        pub const $rows: &[(&'static str, &'static str)] = &[
            $((stringify!($name), $value)),*
        ];
    };
}

// Keep narrow wire representations on constants while exposing a uniform u32 view to renderers. All
// current codes are nonnegative and fit u32, including the i32 trap family; a future negative code
// would require revisiting the row representation rather than silently treating it as unsigned.
macro_rules! abi_enum_family {
    (
        $rows:ident : type $alias:ident = $repr:ty {
            $( $name:ident = $value:literal ),* $(,)?
        }
    ) => {
        /// Raw integer representation of the wire-code family named by this alias.
        ///
        /// This is not a validated enum or a distinct Rust type: unrelated families with the same
        /// representation can be mixed accidentally. Use this family's named constants and verify
        /// that the receiving host supports the selected operation and payload representation.
        /// Unknown values have no shared meaning; zero is valid only in families that declare it.
        /// The crate-level wire code family guide identifies each alias's purpose.
        pub type $alias = $repr;
        $(
            /// Wire code for the case identified by this constant within its integer family.
            ///
            /// Use it only with the matching operation and alias. The adjacent declaration comments
            /// describe the case; the numeric value is neither a Rust enum ordinal nor a type ID.
            /// See the crate-level wire code family guide for the consuming operations.
            pub const $name: $alias = $value;
        )*
        /// Ordered `(Rust constant name, wire code)` rows for this integer family.
        ///
        /// The same declaration list produces the individual constants. Rows widen each nonnegative
        /// code to `u32`; constants retain the declared representation (`u8`, `u32`, or `i32`).
        /// There is no sentinel row, and order need not match numeric code order. A row's presence
        /// neither validates caller input nor establishes support in every host operation.
        pub const $rows: &[(&'static str, u32)] = &[
            $((stringify!($name), $value)),*
        ];
    };
}

// The resolver must search the same rows that payload renderers publish; a second hand-maintained
// match would risk accepting a carrier that introspection omits, or omitting a published carrier.
macro_rules! abi_diagnostics {
    (
        $(( $kind:literal, $carrier:literal, $symbol:literal )),* $(,)?
    ) => {
        /// Ordered `(diagnostic kind, carrier spelling, runtime symbol)` triples for lookup.
        ///
        /// Kinds are the exact internal spellings `nota`, `mone`, `scribe`, and `vide`, not
        /// localized source words. Carriers are ABI spellings: notably `float` selects the f32
        /// symbol and `double` the f64 symbol. Not every kind/carrier combination is listed;
        /// absence means no mapping here, not that a runtime has been probed. No sentinel or
        /// wildcard rows exist.
        pub const DIAGNOSTIC_SYMBOLS_V1: &[(&str, &str, &str)] = &[
            $(($kind, $carrier, $symbol)),*
        ];

        /// Look up a diagnostic link name by exact, case-sensitive `(kind, carrier)` spelling.
        ///
        /// Inputs use the internal names in [`DIAGNOSTIC_SYMBOLS_V1`], with no trimming, locale
        /// translation, type widening, or carrier fallback. Empty strings and unlisted combinations
        /// return `None`; this does not distinguish an unknown kind from an unsupported carrier.
        /// `Some` borrows a static symbol string, independent of the input strings' lifetimes.
        ///
        /// The linear search returns the first matching row if duplicate pairs are declared. It
        /// allocates nothing, performs no host lookup, emits no diagnostic, and has no panic path.
        pub fn diagnostic_symbol_v1(kind: &str, carrier: &str) -> Option<&'static str> {
            DIAGNOSTIC_SYMBOLS_V1
                .iter()
                .find(|(candidate_kind, candidate_carrier, _)| {
                    *candidate_kind == kind && *candidate_carrier == carrier
                })
                .map(|(_, _, symbol)| *symbol)
        }
    };
}

/// Reserved gradient-family discriminator for a multi-family opaque-handle namespace.
///
/// The zero value is reserved metadata, not a null gradient pointer or an allocated handle. No
/// in-tree consumer uses this discriminator; gradient symbol calls do not gain validation from it.
pub const GRADIENT_HANDLE_TYPE: u32 = 0;

/// Discriminator naming the WGSL gradient-index family, rather than a runtime-managed pointer.
///
/// This value is not a buffer index and does not allocate or register a buffer. No in-tree consumer
/// uses it to validate [`GradientWgslHandle`]; live host-registry integration is not verified.
pub const GRADIENT_WGSL_HANDLE_TYPE: u32 = 1;

/// Transparent `u32` wrapper intended to identify a gradient buffer in a WebGPU host registry.
///
/// The public `.0` field is the raw registry index, not a pointer, byte offset, or ownership token.
/// Construction accepts every `u32`, including zero, without checking registry membership. Copying
/// the wrapper does not retain a buffer, and dropping it does not release one. This crate defines
/// no invalid-index sentinel or index lifetime; live host-registry integration is not verified.
/// There are no associated C ABI entry points for this wrapper.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct GradientWgslHandle(pub u32);

// Gradient storage has its own symbol rows, appended after SYMBOL_ROWS by payload assembly. These
// names describe host-managed gradient storage; they do not operate on GradientWgslHandle indices.
abi_string_family! {
    GRADIENT_SYMBOL_ROWS {
        // Create zeroed, shape-tagged f32 storage; the returned handle is host-owned.
        SYMBOL_GRADIENT_CREATE = "__faber_rt_v1_gradient_create",
        // Add incoming f32 cells after the host checks rank and shape equality.
        SYMBOL_GRADIENT_ACCUMULATE = "__faber_rt_v1_gradient_accumulate",
        // Read a view of gradient cells and shape, not a by-value copy of the storage.
        SYMBOL_GRADIENT_READ = "__faber_rt_v1_gradient_read",
        // Reset the existing storage in place without changing its shape.
        SYMBOL_GRADIENT_ZERO = "__faber_rt_v1_gradient_zero",
    }
}

abi_string_family! {
    SYMBOL_ROWS {
        // Lifecycle entry points establish and release the runtime context used by host calls. The
        // ABI table itself neither creates that context nor enforces call ordering.
        SYMBOL_INIT = "__faber_rt_v1_init",
        SYMBOL_SHUTDOWN = "__faber_rt_v1_shutdown",
        // Output, assertion, and fatal paths name effects in the host; accessing these strings has
        // no effect. A fatal/trap symbol is not an ordinary status-returning operation.
        SYMBOL_WRITE_NOTA_TEXT = "__faber_rt_v1_write_nota_text",
        SYMBOL_ASSERT = "__faber_rt_v1_assert",
        SYMBOL_ASSERT_MESSAGE = "__faber_rt_v1_assert_message",
        SYMBOL_FATAL = "__faber_rt_v1_fatal",
        SYMBOL_FATAL_OPAQUE = "__faber_rt_v1_fatal_opaque",
        // `(ctx, message slice, kind: i32) -> !`: a Faber-raised failure. The host prints the trap
        // line for `kind` and exits with its sysexits class (`TRAP_KIND_*`), like the runner.
        SYMBOL_TRAP = "__faber_rt_v1_trap",
        // Formatting is a fixed set of typed argument shapes, not a variadic host call. Suffixes
        // describe value arguments in order; context/template/result carriers are not encoded
        // there.
        SYMBOL_FORMAT_I64 = "__faber_rt_v1_format_i64",
        SYMBOL_FORMAT_I1 = "__faber_rt_v1_format_i1",
        SYMBOL_FORMAT_I64_I64 = "__faber_rt_v1_format_i64_i64",
        SYMBOL_FORMAT_D64_D64 = "__faber_rt_v1_format_d64_d64",
        SYMBOL_FORMAT_I64_I64_I64 = "__faber_rt_v1_format_i64_i64_i64",
        SYMBOL_FORMAT_F64 = "__faber_rt_v1_format_f64",
        // `display_fractus` keeps f32 precision (`0.1f32` renders `0.1`, not the widened
        // `0.10000000149011612` an f64 carrier would produce).
        SYMBOL_FORMAT_F32 = "__faber_rt_v1_format_f32",
        SYMBOL_FORMAT_TEXT = "__faber_rt_v1_format_text",
        SYMBOL_FORMAT_TEXT_TEXT = "__faber_rt_v1_format_text_text",
        SYMBOL_FORMAT_TEXT_I64 = "__faber_rt_v1_format_text_i64",
        SYMBOL_FORMAT_I64_TEXT = "__faber_rt_v1_format_i64_text",
        SYMBOL_FORMAT_TEXT_TEXT_TEXT = "__faber_rt_v1_format_text_text_text",
        SYMBOL_FORMAT_TEXT_I64_I1 = "__faber_rt_v1_format_text_i64_i1",
        // Opaque collection formatting needs host knowledge of the handle; the pointer spelling
        // alone does not authorize dereferencing arbitrary memory.
        SYMBOL_FORMAT_1_PTR_TO_PTR = "__faber_rt_v1_format_1_ptr_to_ptr",
        // A single option (`T ∪ none`) argument plus payload value kind. The LLVM
        // compiler now emits the generic descriptor entry below; this fixed row remains a
        // compatibility entry for already-generated LLVM modules.
        SYMBOL_FORMAT_OPTION = "__faber_rt_v1_format_option",
        // Generic typed descriptor slice used by newly emitted template calls; its argument
        // count and kinds travel in one flat array rather than in shape-specific symbols.
        SYMBOL_FORMAT_ARGS = "__faber_rt_v1_format_args",
        // Render one exact decimal expression using the shared ¶ layout renderer.
        SYMBOL_FORMAT_VALUE_D64 = "__faber_rt_v1_format_value_d64",
        // Text and ASCII have distinct carriers: text uses a byte-slice descriptor, ASCII a
        // NUL-terminated payload. Equality symbols compare contents, not pointer identities.
        SYMBOL_TEXT_LENGTH = "__faber_rt_v1_text_length",
        SYMBOL_TEXT_CONCAT = "__faber_rt_v1_text_concat",
        SYMBOL_TEXT_EQ = "__faber_rt_v1_text_eq",
        SYMBOL_TEXT_NE = "__faber_rt_v1_text_ne",
        SYMBOL_ASCII_EQ = "__faber_rt_v1_ascii_eq",
        SYMBOL_ASCII_NE = "__faber_rt_v1_ascii_ne",
        SYMBOL_TEXT_IS_EMPTY = "__faber_rt_v1_text_is_empty",
        SYMBOL_TEXT_CONTAINS = "__faber_rt_v1_text_contains",
        SYMBOL_TEXT_STARTS_WITH = "__faber_rt_v1_text_starts_with",
        SYMBOL_TEXT_ENDS_WITH = "__faber_rt_v1_text_ends_with",
        SYMBOL_TEXT_UPPERCASE = "__faber_rt_v1_text_uppercase",
        SYMBOL_TEXT_LOWERCASE = "__faber_rt_v1_text_lowercase",
        SYMBOL_TEXT_TRIM = "__faber_rt_v1_text_trim",
        SYMBOL_TEXT_SLICE = "__faber_rt_v1_text_slice",
        SYMBOL_TEXT_SPLIT = "__faber_rt_v1_text_split",
        SYMBOL_TEXT_JOIN_LIST = "__faber_rt_v1_text_join_list",
        SYMBOL_TEXT_REPLACE = "__faber_rt_v1_text_replace",
        // Parsing and its `_or` recovery rows are separate link names so fallback handling does not
        // change the signature or error policy of an ordinary conversion.
        SYMBOL_TEXT_PARSE_INTEGER = "__faber_rt_v1_text_parse_integer",
        SYMBOL_TEXT_PARSE_FLOAT = "__faber_rt_v1_text_parse_float",
        // (text handle, part) -> i64: part 0 is the carrier, part 1 is
        // status (0 success, 1 invalid spelling, 2 out of range).
        SYMBOL_TEXT_PARSE_D64 = "__faber_rt_v1_text_parse_d64",
        SYMBOL_FLOAT_TO_D64 = "__faber_rt_v1_float_to_d64",
        SYMBOL_TEXT_PARSE_INTEGER_OR = "__faber_rt_v1_text_parse_integer_or",
        SYMBOL_TEXT_PARSE_FLOAT_OR = "__faber_rt_v1_text_parse_float_or",
        SYMBOL_TEXT_TRUTHY = "__faber_rt_v1_text_truthy",
        SYMBOL_TEXT_I64 = "__faber_rt_v1_text_i64",
        SYMBOL_TEXT_F64 = "__faber_rt_v1_text_f64",
        SYMBOL_TEXT_I1 = "__faber_rt_v1_text_i1",
        // Transcendental scalar operations are host calls because core Wasm has no math ABI.
        // Float operands and results use the f64 carrier; an f32 result is rounded in the emitter.
        SYMBOL_SCALAR_MATH_ABS = "__faber_rt_v1_scalar_math_abs",
        SYMBOL_SCALAR_MATH_SQRT = "__faber_rt_v1_scalar_math_sqrt",
        // Scalar `rsqrt` is emitted inline as `1 / sqrt`, so no host import is
        // called; the symbol keeps the v1 name table one entry per function.
        SYMBOL_SCALAR_MATH_RSQRT = "__faber_rt_v1_scalar_math_rsqrt",
        SYMBOL_SCALAR_MATH_CBRT = "__faber_rt_v1_scalar_math_cbrt",
        SYMBOL_SCALAR_MATH_EXP = "__faber_rt_v1_scalar_math_exp",
        SYMBOL_SCALAR_MATH_LN = "__faber_rt_v1_scalar_math_ln",
        SYMBOL_SCALAR_MATH_LOG10 = "__faber_rt_v1_scalar_math_log10",
        SYMBOL_SCALAR_MATH_SIN = "__faber_rt_v1_scalar_math_sin",
        SYMBOL_SCALAR_MATH_COS = "__faber_rt_v1_scalar_math_cos",
        SYMBOL_SCALAR_MATH_TAN = "__faber_rt_v1_scalar_math_tan",
        SYMBOL_SCALAR_MATH_ASIN = "__faber_rt_v1_scalar_math_asin",
        SYMBOL_SCALAR_MATH_ACOS = "__faber_rt_v1_scalar_math_acos",
        SYMBOL_SCALAR_MATH_ATAN = "__faber_rt_v1_scalar_math_atan",
        SYMBOL_SCALAR_MATH_SINH = "__faber_rt_v1_scalar_math_sinh",
        SYMBOL_SCALAR_MATH_COSH = "__faber_rt_v1_scalar_math_cosh",
        SYMBOL_SCALAR_MATH_TANH = "__faber_rt_v1_scalar_math_tanh",
        SYMBOL_SCALAR_MATH_ASINH = "__faber_rt_v1_scalar_math_asinh",
        SYMBOL_SCALAR_MATH_ACOSH = "__faber_rt_v1_scalar_math_acosh",
        SYMBOL_SCALAR_MATH_ATANH = "__faber_rt_v1_scalar_math_atanh",
        SYMBOL_SCALAR_MATH_EXP2 = "__faber_rt_v1_scalar_math_exp2",
        SYMBOL_SCALAR_MATH_EXPM1 = "__faber_rt_v1_scalar_math_expm1",
        SYMBOL_SCALAR_MATH_LOG1P = "__faber_rt_v1_scalar_math_log1p",
        SYMBOL_SCALAR_MATH_LOG2 = "__faber_rt_v1_scalar_math_log2",
        SYMBOL_SCALAR_ATAN2 = "__faber_rt_v1_scalar_atan2",
        SYMBOL_SCALAR_HYPOT = "__faber_rt_v1_scalar_hypot",
        SYMBOL_ASCII_TRUTHY = "__faber_rt_v1_ascii_truthy",
        // Opaque `inf` handles own unbounded Magnus values. Arithmetic rows never narrow to an
        // LLVM scalar; operation errors return a non-OK status for the caller to trap or recover.
        // `(ctx, value: i64) -> ptr_result`; `value` is widened exactly.
        SYMBOL_INF_INT = "__faber_rt_v1_inf_int",
        // `(ctx, low: i64, high: i64) -> ptr_result`; the words form a two's-complement i128.
        SYMBOL_INF_WIDE = "__faber_rt_v1_inf_wide",
        // `(ctx, text: slice, radix: i32) -> ptr_result`; radix is 2, 8, 10 or 16.
        SYMBOL_INF_PARSE = "__faber_rt_v1_inf_parse",
        // `(ctx, value: f64, rounding: u32) -> ptr_result`; non-finite input is invalid.
        SYMBOL_INF_FROM_FLOAT = "__faber_rt_v1_inf_from_float",
        // `(ctx, lhs: ptr, rhs: ptr, op: u32) -> ptr_result`; codes are INF_BINARY_*.
        SYMBOL_INF_BINARY = "__faber_rt_v1_inf_binary",
        // `(ctx, value: ptr, count: ptr, direction: u32) -> ptr_result`; codes are INF_SHIFT_*.
        SYMBOL_INF_SHIFT = "__faber_rt_v1_inf_shift",
        // `(ctx, value: ptr) -> ptr_result`.
        SYMBOL_INF_NEG = "__faber_rt_v1_inf_neg",
        // `(ctx, lhs: ptr, rhs: ptr, out: ptr<i32>) -> status`; output is -1, 0 or 1.
        SYMBOL_INF_COMPARE = "__faber_rt_v1_inf_compare",
        // `(ctx, value: ptr) -> ptr_result` containing the decimal text handle.
        SYMBOL_INF_TEXT = "__faber_rt_v1_inf_text",
        // `(ctx, value: ptr, out: ptr<f64>) -> status`.
        SYMBOL_INF_TO_FLOAT = "__faber_rt_v1_inf_to_float",
        // `(ctx, value: ptr, float: f64, out: ptr<i32>) -> status`; 2 is unordered (NaN).
        SYMBOL_INF_FLOAT_COMPARE = "__faber_rt_v1_inf_float_compare",
        // Filesystem effects belong to the host. Returned text, line arrays, and byte sequences are
        // different carriers even when their source is the same file.
        SYMBOL_SOLUM_READ_TEXT = "__faber_rt_v1_solum_read_text",
        SYMBOL_SOLUM_READ_LINES = "__faber_rt_v1_solum_read_lines",
        SYMBOL_SOLUM_READ_BYTES = "__faber_rt_v1_solum_read_bytes",
        SYMBOL_SOLUM_WRITE_TEXT = "__faber_rt_v1_solum_write_text",
        // Valor boxing/extraction refines dynamic data to a requested payload family. Getter
        // failures must be handled through their host result contract, not guessed from the name.
        SYMBOL_VALOR_I64 = "__faber_rt_v1_valor_i64",
        SYMBOL_VALOR_F64 = "__faber_rt_v1_valor_f64",
        SYMBOL_VALOR_I1 = "__faber_rt_v1_valor_i1",
        SYMBOL_VALOR_TEXT = "__faber_rt_v1_valor_text",
        SYMBOL_VALOR_ASCII = "__faber_rt_v1_valor_ascii",
        SYMBOL_VALOR_NIHIL = "__faber_rt_v1_valor_nihil",
        SYMBOL_VALOR_GET_I64 = "__faber_rt_v1_valor_get_i64",
        SYMBOL_VALOR_GET_F64 = "__faber_rt_v1_valor_get_f64",
        SYMBOL_VALOR_GET_I1 = "__faber_rt_v1_valor_get_i1",
        SYMBOL_VALOR_GET_TEXT = "__faber_rt_v1_valor_get_text",
        SYMBOL_VALOR_GET_ASCII = "__faber_rt_v1_valor_get_ascii",
        SYMBOL_VALOR_GET_NIHIL = "__faber_rt_v1_valor_get_nihil",
        // Dynamic-value membership: payload, VALOR_CLASS_* selector, and optional origin tag.
        SYMBOL_VALOR_IS = "__faber_rt_v1_valor_is",
        // Octeti byte sequences are opaque host values, not borrowed slices inferred from a ptr.
        // Text/ASCII conversions therefore have explicit construction and extraction rows.
        SYMBOL_OCTETI_NEW = "__faber_rt_v1_octeti_new",
        SYMBOL_OCTETI_APPEND = "__faber_rt_v1_octeti_append",
        SYMBOL_OCTETI_GET = "__faber_rt_v1_octeti_get",
        SYMBOL_OCTETI_LENGTH = "__faber_rt_v1_octeti_length",
        SYMBOL_OCTETI_FROM_TEXT = "__faber_rt_v1_octeti_from_text",
        SYMBOL_OCTETI_FROM_ASCII = "__faber_rt_v1_octeti_from_ascii",
        SYMBOL_OCTETI_GET_TEXT = "__faber_rt_v1_octeti_get_text",
        SYMBOL_OCTETI_GET_ASCII = "__faber_rt_v1_octeti_get_ascii",
        // Instant conversion and retagging use INSTANS_PRECISION_* selectors. Explicit text
        // extraction is separate from the diagnostic display row below.
        SYMBOL_INSTANS_FROM_TEXT = "__faber_rt_v1_instans_from_text",
        SYMBOL_INSTANS_FROM_VALOR = "__faber_rt_v1_instans_from_valor",
        SYMBOL_INSTANS_RETAG = "__faber_rt_v1_instans_retag",
        SYMBOL_INSTANS_GET_TEXT = "__faber_rt_v1_instans_get_text",
        // `⊥` default for aggregate/opaque payload extraction. `expr ↦ T ⊥ recovery` lowers to a
        // fixed-signature `(payload + fallback → payload)` row per closed-set conversion, so the
        // host substitutes the fallback on a missing or wrong-typed payload instead of aborting.
        // Parse `_or` rows and `option_get_or` are the same closed-set mechanism; `valor_cape` is
        // the fac/cape channel, not this inline `⊥` fallback.
        SYMBOL_VALOR_GET_I64_OR = "__faber_rt_v1_valor_get_i64_or",
        SYMBOL_VALOR_GET_F64_OR = "__faber_rt_v1_valor_get_f64_or",
        SYMBOL_VALOR_GET_I1_OR = "__faber_rt_v1_valor_get_i1_or",
        SYMBOL_VALOR_GET_TEXT_OR = "__faber_rt_v1_valor_get_text_or",
        SYMBOL_VALOR_GET_ASCII_OR = "__faber_rt_v1_valor_get_ascii_or",
        SYMBOL_VALOR_GET_OCTETI_OR = "__faber_rt_v1_valor_get_octeti_or",
        SYMBOL_VALOR_GET_ARRAY_OR = "__faber_rt_v1_valor_get_array_or",
        SYMBOL_VALOR_GET_MAP_OR = "__faber_rt_v1_valor_get_map_or",
        SYMBOL_VALOR_GET_GENUS_OR = "__faber_rt_v1_valor_get_genus_or",
        SYMBOL_OCTETI_GET_TEXT_OR = "__faber_rt_v1_octeti_get_text_or",
        SYMBOL_OCTETI_GET_ASCII_OR = "__faber_rt_v1_octeti_get_ascii_or",
        SYMBOL_INSTANS_FROM_TEXT_OR = "__faber_rt_v1_instans_from_text_or",
        SYMBOL_INSTANS_FROM_VALOR_OR = "__faber_rt_v1_instans_from_valor_or",
        SYMBOL_INSTANS_DISPLAY = "__faber_rt_v1_instans_display",
        SYMBOL_NUMERUS_OVERFLOW = "__faber_rt_v1_numerus_overflow",
        // Pointer-carried comparison/conversion names do not declare generic pointer semantics; the
        // emitter must select a supported payload family and matching host signature.
        SYMBOL_COMPARE_LT = "__faber_rt_v1_compare_lt_2_ptr_ptr_to_i1",
        SYMBOL_COMPARE_GT = "__faber_rt_v1_compare_gt_2_ptr_ptr_to_i1",
        SYMBOL_COMPARE_LTE = "__faber_rt_v1_compare_lte_2_ptr_ptr_to_i1",
        SYMBOL_COMPARE_GTE = "__faber_rt_v1_compare_gte_2_ptr_ptr_to_i1",
        SYMBOL_COMPARE_EQ = "__faber_rt_v1_compare_eq_2_ptr_ptr_to_i1",
        SYMBOL_COMPARE_NE = "__faber_rt_v1_compare_ne_2_ptr_ptr_to_i1",
        SYMBOL_CONVERT_RUNTIME_PTR = "__faber_rt_v1_convert_runtime_1_ptr_to_ptr",
        SYMBOL_TEMPUS_NUNC = "__faber_rt_v1_tempus_nunc",
        // Async tempus wait (`dormiet`/`expectet`). The LLVM lane inlines a `poll` sleep; the wasm
        // module cannot syscall, so the wait is a closed-set host row taking the millisecond
        // duration (`numerus` i64) and returning the vacuum payload. The wasm host sleeps; the stub
        // host default-values the import (instant wait).
        SYMBOL_TEMPUS_WAIT = "__faber_rt_v1_tempus_wait",
        // Serialization/parsing providers exchange valor/text handles through named host calls; the
        // grammar and provider implementation do not live in this crate.
        SYMBOL_TOML_SOLVE = "__faber_rt_v1_toml_solve",
        SYMBOL_VALOR_CAPE = "__faber_rt_v1_valor_cape",
        SYMBOL_JSON_PANGE = "__faber_rt_v1_json_pange",
        SYMBOL_JSON_SOLVE = "__faber_rt_v1_json_solve",
        SYMBOL_JSON_TEMPTA = "__faber_rt_v1_json_tempta",
        SYMBOL_VALOR_OCTETI = "__faber_rt_v1_valor_octeti",
        SYMBOL_VALOR_ARRAY = "__faber_rt_v1_valor_array",
        SYMBOL_VALOR_MAP = "__faber_rt_v1_valor_map",
        SYMBOL_VALOR_GET_OCTETI = "__faber_rt_v1_valor_get_octeti",
        SYMBOL_VALOR_GET_ARRAY = "__faber_rt_v1_valor_get_array",
        SYMBOL_VALOR_GET_MAP = "__faber_rt_v1_valor_get_map",
        // Closed genus field-layout contract; see `GENUS_FIELD_POLICY_*`.
        SYMBOL_VALOR_GENUS = "__faber_rt_v1_valor_genus",
        SYMBOL_VALOR_GET_GENUS = "__faber_rt_v1_valor_get_genus",
        // Collections carry an element kind in their host representation. Range and optional access
        // consolidate several operations under the selector families declared below.
        SYMBOL_ARRAY_NEW = "__faber_rt_v1_array_new",
        SYMBOL_ARRAY_PUSH = "__faber_rt_v1_array_push",
        SYMBOL_ARRAY_EXTEND = "__faber_rt_v1_array_extend",
        SYMBOL_ARRAY_LENGTH = "__faber_rt_v1_array_length",
        SYMBOL_ARRAY_GET = "__faber_rt_v1_array_get",
        SYMBOL_ARRAY_SET = "__faber_rt_v1_array_set",
        SYMBOL_ARRAY_CLONE = "__faber_rt_v1_array_clone",
        SYMBOL_ARRAY_CONTAINS = "__faber_rt_v1_array_contains",
        SYMBOL_ARRAY_IS_EMPTY = "__faber_rt_v1_array_is_empty",
        SYMBOL_ARRAY_REVERSE = "__faber_rt_v1_array_reverse",
        SYMBOL_ARRAY_RANGE = "__faber_rt_v1_array_range",
        SYMBOL_ARRAY_OPTION = "__faber_rt_v1_array_option",
        SYMBOL_ARRAY_SORT = "__faber_rt_v1_array_sort",
        SYMBOL_ARRAY_SORT_TEXT = "__faber_rt_v1_array_sort_text",
        // Key-based sorting receives precomputed keys, keeping callback execution out of this fixed
        // host-call boundary.
        SYMBOL_ARRAY_SORT_BY_KEYS = "__faber_rt_v1_array_sort_by_keys",
        SYMBOL_ARRAY_SUM = "__faber_rt_v1_array_sum",
        // Process `argumenta`: captured argv excluding host argv[0], returned as a `lista<textus>`
        // handle for `incipit argumenta`.
        SYMBOL_ARGUMENTS = "__faber_rt_v1_arguments",
        // Options can be host boxes or null-encoded values depending on the emitted path. A caller
        // must retain the payload kind: these names do not make an option self-describing.
        SYMBOL_OPTION_NONE = "__faber_rt_v1_option_none",
        SYMBOL_OPTION_SOME = "__faber_rt_v1_option_some",
        SYMBOL_OPTION_IS_PRESENT = "__faber_rt_v1_option_is_present",
        SYMBOL_OPTION_GET = "__faber_rt_v1_option_get",
        SYMBOL_OPTION_GET_OR = "__faber_rt_v1_option_get_or",
        // Boxed aggregate options preserve their payload pointer; the emitted program, not the
        // symbol table, knows the aggregate layout required to read it.
        SYMBOL_OPTION_UNWRAP_PTR = "__faber_rt_v1_option_unwrap_ptr",
        // Map keys and values have separate kinds. Optional lookup and required lookup use
        // different rows; absence is not interchangeable with an invalid map handle.
        SYMBOL_MAP_NEW = "__faber_rt_v1_map_new",
        SYMBOL_MAP_PUT = "__faber_rt_v1_map_put",
        SYMBOL_MAP_OPTION = "__faber_rt_v1_map_option",
        SYMBOL_MAP_GET = "__faber_rt_v1_map_get",
        SYMBOL_MAP_CONTAINS = "__faber_rt_v1_map_contains",
        SYMBOL_MAP_DELETE = "__faber_rt_v1_map_delete",
        SYMBOL_MAP_LENGTH = "__faber_rt_v1_map_length",
        SYMBOL_MAP_IS_EMPTY = "__faber_rt_v1_map_is_empty",
        SYMBOL_MAP_KEYS = "__faber_rt_v1_map_keys",
        SYMBOL_MAP_VALUES = "__faber_rt_v1_map_values",
        // Canonicalize a tuple key by its typed fields so separately built equal tuples share a handle.
        SYMBOL_MAP_TUPLE_KEY = "__faber_rt_v1_map_tuple_key",
        // Attach a structural key descriptor (field offsets/kinds or option layout) to a map/set.
        SYMBOL_MAP_SET_KEY_DESC = "__faber_rt_v1_map_set_key_desc",
        // Specialized indexed assignment for a text key and i64 value; ptr denotes the key carrier,
        // not a promise of arbitrary aggregate layout support.
        SYMBOL_AGGREGATE_SET_INDEX_PTR_I64 = "__faber_rt_v1_aggregate_set_index_ptr_i64",
        SYMBOL_VALOR_TENSOR = "__faber_rt_v1_valor_tensor",
        // Set/array conversion and set algebra use explicit rows so a host can enforce compatible
        // element kinds rather than interpreting unrelated opaque handles as interchangeable.
        SYMBOL_SET_NEW = "__faber_rt_v1_set_new",
        SYMBOL_SET_ADD = "__faber_rt_v1_set_add",
        SYMBOL_SET_CONTAINS = "__faber_rt_v1_set_contains",
        SYMBOL_SET_DELETE = "__faber_rt_v1_set_delete",
        SYMBOL_SET_LENGTH = "__faber_rt_v1_set_length",
        SYMBOL_SET_IS_EMPTY = "__faber_rt_v1_set_is_empty",
        SYMBOL_SET_FROM_ARRAY = "__faber_rt_v1_set_from_array",
        SYMBOL_ARRAY_FROM_SET = "__faber_rt_v1_array_from_set",
        SYMBOL_SET_UNION = "__faber_rt_v1_set_union",
        SYMBOL_SET_INTERSECTION = "__faber_rt_v1_set_intersection",
        SYMBOL_SET_DIFFERENCE = "__faber_rt_v1_set_difference",
        SYMBOL_SET_SYMMETRIC_DIFFERENCE = "__faber_rt_v1_set_symmetric_difference",
        SYMBOL_SET_IS_SUBSET = "__faber_rt_v1_set_is_subset",
        SYMBOL_SET_IS_SUPERSET = "__faber_rt_v1_set_is_superset",
        // Tensor operations are shape-aware host calls. VALUE_KIND_* selects cells; the shape and
        // rank travel separately and cannot be reconstructed from the kind code.
        SYMBOL_TENSOR_NEW = "__faber_rt_v1_tensor_new",
        SYMBOL_TENSOR_CREATE = "__faber_rt_v1_tensor_create",
        // The flat→tensor row takes `(seed, shape, flat, fill)`: the seed tensor, the shape
        // row, the flat cell row, and the zero fill word. Every wasm bridge (collection op,
        // scan, tensor lift, flat conversion) emits this order, and a host must read the
        // parameters in the same order.
        SYMBOL_TENSOR_FROM_FLAT = "__faber_rt_v1_tensor_from_flat",
        SYMBOL_TENSOR_LENGTH = "__faber_rt_v1_tensor_length",
        SYMBOL_TENSOR_RANK = "__faber_rt_v1_tensor_rank",
        SYMBOL_TENSOR_AXIS = "__faber_rt_v1_tensor_axis",
        SYMBOL_TENSOR_SHAPE = "__faber_rt_v1_tensor_shape",
        SYMBOL_TENSOR_SHAPE_ERROR_TEXT = "__faber_rt_v1_tensor_shape_error_text",
        SYMBOL_TENSOR_SHAPE_CHECK_FAILURE = "__faber_rt_v1_tensor_shape_check_failure",
        SYMBOL_TENSOR_RESHAPE = "__faber_rt_v1_tensor_reshape",
        SYMBOL_TENSOR_GET = "__faber_rt_v1_tensor_get",
        SYMBOL_TENSOR_SET = "__faber_rt_v1_tensor_set",
        SYMBOL_TENSOR_FILL = "__faber_rt_v1_tensor_fill",
        SYMBOL_TENSOR_FLATTEN = "__faber_rt_v1_tensor_flatten",
        SYMBOL_TENSOR_MATERIALIZE = "__faber_rt_v1_tensor_materialize",
        SYMBOL_TENSOR_SLICE = "__faber_rt_v1_tensor_slice",
        SYMBOL_TENSOR_ADD = "__faber_rt_v1_tensor_add",
        SYMBOL_TENSOR_SUB = "__faber_rt_v1_tensor_sub",
        SYMBOL_TENSOR_MUL = "__faber_rt_v1_tensor_mul",
        SYMBOL_TENSOR_MATMUL = "__faber_rt_v1_tensor_matmul",
        SYMBOL_TENSOR_SUM = "__faber_rt_v1_tensor_sum",
        SYMBOL_TENSOR_MEAN = "__faber_rt_v1_tensor_mean",
        SYMBOL_TENSOR_MAX = "__faber_rt_v1_tensor_max",
        SYMBOL_TENSOR_MIN = "__faber_rt_v1_tensor_min",
        SYMBOL_TENSOR_CONVERT = "__faber_rt_v1_tensor_convert",
        SYMBOL_TENSOR_CONVERT_STORE = "__faber_rt_v1_tensor_convert_store",
        SYMBOL_SPARSE_NEW = "__faber_rt_v1_sparse_new",
        // Sparse values have separate access/materialization rows rather than sharing dense tensor
        // access signatures merely because both return cells.
        SYMBOL_SPARSE_GET = "__faber_rt_v1_sparse_get",
        SYMBOL_SPARSE_SET = "__faber_rt_v1_sparse_set",
        SYMBOL_SPARSE_NONZERO = "__faber_rt_v1_sparse_nonzero",
        SYMBOL_SPARSE_RANK = "__faber_rt_v1_sparse_rank",
        SYMBOL_SPARSE_DENSIFY = "__faber_rt_v1_sparse_densify",
        SYMBOL_SPARSE_FROM_TENSOR = "__faber_rt_v1_sparse_from_tensor",
        // Regex construction accepts either text, ASCII, or a static literal descriptor. Those
        // input carriers are distinct even though they produce the same opaque regex family.
        SYMBOL_REGEX_FROM_TEXT = "__faber_rt_v1_regex_from_text",
        SYMBOL_REGEX_FROM_ASCII = "__faber_rt_v1_regex_from_ascii",
        SYMBOL_REGEX_GET_TEXT = "__faber_rt_v1_regex_get_text",
        SYMBOL_REGEX_LITERAL_1_PTR_TO_PTR = "__faber_rt_v1_regex_literal_1_ptr_to_ptr",
        // Regex and match operations share spellings, not physical signatures, across targets. The
        // native host takes context first: matches/start/end write scalars through trailing output
        // pointers and return status; the others return status plus a handle (text, match, or
        // array). A successful null handle is none: no match, absent group, or unknown name.
        // Start/end offsets count code points, with an exclusive end, not UTF-8 byte positions.
        // Wasm imports use opaque handles with option handles for find/group results and list
        // handles for bulk results. Receiver ownership determines the prefix: regex_*, match_*, or
        // text_escape for the text receiver.
        SYMBOL_REGEX_MATCHES = "__faber_rt_v1_regex_matches",
        SYMBOL_REGEX_FIND = "__faber_rt_v1_regex_find",
        SYMBOL_REGEX_FIND_ALL = "__faber_rt_v1_regex_find_all",
        SYMBOL_REGEX_SPLIT = "__faber_rt_v1_regex_split",
        SYMBOL_REGEX_REPLACE = "__faber_rt_v1_regex_replace",
        SYMBOL_REGEX_REPLACE_EACH = "__faber_rt_v1_regex_replace_each",
        SYMBOL_TEXT_ESCAPE = "__faber_rt_v1_text_escape",
        SYMBOL_MATCH_TEXT = "__faber_rt_v1_match_text",
        SYMBOL_MATCH_START = "__faber_rt_v1_match_start",
        SYMBOL_MATCH_END = "__faber_rt_v1_match_end",
        SYMBOL_MATCH_GROUP = "__faber_rt_v1_match_group",
        SYMBOL_MATCH_NAMED = "__faber_rt_v1_match_named",
        // Input reads return a host text carrier; `0` counts value arguments, not the context.
        SYMBOL_READ_LINE_0_TO_PTR = "__faber_rt_v1_read_line_0_to_ptr",
        // Interval construction retains bound inclusivity and optional step information;
        // materialization explicitly chooses an array or tensor result carrier.
        SYMBOL_INTERVAL_NEW = "__faber_rt_v1_interval_new",
        SYMBOL_INTERVAL_NEW_STEPPED = "__faber_rt_v1_interval_new_stepped",
        SYMBOL_INTERVAL_INTERSECT = "__faber_rt_v1_interval_intersect",
        SYMBOL_INTERVAL_UNION = "__faber_rt_v1_interval_union",
        SYMBOL_INTERVAL_LENGTH = "__faber_rt_v1_interval_length",
        SYMBOL_INTERVAL_CONTAINS = "__faber_rt_v1_interval_contains",
        SYMBOL_INTERVAL_CLAMP_I64 = "__faber_rt_v1_interval_clamp_i64",
        SYMBOL_INTERVAL_CLAMP = "__faber_rt_v1_interval_clamp",
        SYMBOL_INTERVAL_MATERIALIZE_ARRAY = "__faber_rt_v1_interval_materialize_array",
        SYMBOL_INTERVAL_MATERIALIZE_TENSOR = "__faber_rt_v1_interval_materialize_tensor",
        // CLI parsing populates a typed host-side table before its accessors run. Field getter
        // suffixes select pointer/i64/f64/boolean carriers, not source-language field names.
        SYMBOL_CLI_PARSE = "__faber_rt_v1_cli_parse",
        SYMBOL_CLI_TABLE = "__faber_rt_v1_cli_table",
        SYMBOL_CLI_FIELD_PTR = "__faber_rt_v1_cli_field_ptr",
        SYMBOL_CLI_FIELD_I64 = "__faber_rt_v1_cli_field_i64",
        SYMBOL_CLI_FIELD_F64 = "__faber_rt_v1_cli_field_f64",
        SYMBOL_CLI_FIELD_I1 = "__faber_rt_v1_cli_field_i1",
        SYMBOL_CLI_SELECTED_COMMAND = "__faber_rt_v1_cli_selected_command",
        SYMBOL_CLI_EXIT_CODE = "__faber_rt_v1_cli_exit_code",
        // Pair an opaque error payload with STATUS_FALLIBLE for the ReturnError channel. The shared
        // symbol avoids per-payload-type names; the caller retains the payload's type and
        // interprets it only after testing the status, rather than treating it as a success value.
        SYMBOL_FALLIBLE_ERROR = "__faber_rt_v1_fallible_error",
        // The generated program defines this entry symbol for the host to call, unlike the runtime
        // symbols the program imports. It is not an extra runtime initialization call.
        SYMBOL_PROGRAM_ENTRY = "__faber_program_entry_v1",
        // GPU transfer/synchronization hooks use a different prefix from CPU host operations. Their
        // presence here does not establish a compiled-in device backend or an execution route.
        SYMBOL_GPU_COPY_IN = "__faber_gpu_v1_copy_in",
        SYMBOL_GPU_READBACK = "__faber_gpu_v1_readback",
        SYMBOL_GPU_SYNC = "__faber_gpu_v1_sync",
        // Shared sermo materialization. `ad 'route'(payload)` opens a stream (route + valor →
        // opaque handle); `SermoSetOpener` replaces the first request frame's payload before
        // consume; `↦ textus` / `↦ valor` materialize inbound frames; the `_or` row is the `⊥`
        // recovery for stream extraction.
        SYMBOL_SERMO_OPEN = "__faber_rt_v1_sermo_open",
        SYMBOL_SERMO_SET_OPENER = "__faber_rt_v1_sermo_set_opener",
        // `(ctx, rows, count) -> status`: install emitted @ ad route adapters for this program.
        SYMBOL_AD_ROUTES_REGISTER = "__faber_rt_v1_ad_routes_register",
        SYMBOL_SERMO_MATERIALIZE_TEXT = "__faber_rt_v1_sermo_materialize_text",
        SYMBOL_SERMO_MATERIALIZE_VALOR = "__faber_rt_v1_sermo_materialize_valor",
        SYMBOL_SERMO_MATERIALIZE_I64_OR = "__faber_rt_v1_sermo_materialize_i64_or",
        // `(ctx, array, interval) -> ptr_result`: copy the interval-selected window into a new list
        // handle; element pointers remain shared while list slots are independent.
        SYMBOL_ARRAY_WINDOW = "__faber_rt_v1_array_window",
        // `(ctx, tensor) -> ptr_result`: materialize a rank-2 tensor with its axes transposed.
        SYMBOL_TENSOR_TRANSPOSE = "__faber_rt_v1_tensor_transpose",
        // `(ctx, dest, src) -> status`: copy source cells into matching destination storage in place.
        SYMBOL_TENSOR_COPY_INTO = "__faber_rt_v1_tensor_copy_into",
        // `(ctx, lhs, rhs, op, result_kind) -> ptr_result`: pairwise elementwise lift of equal lists.
        SYMBOL_ARRAY_LIFT_ZIP = "__faber_rt_v1_array_lift_zip",
        // `(ctx, array, scalar, op, scalar_left, scalar_kind, result_kind) -> ptr_result`: broadcast a scalar.
        SYMBOL_ARRAY_LIFT_SCALAR = "__faber_rt_v1_array_lift_scalar",
        // `(ctx, array, op) -> ptr_result`: unary elementwise lift of a list.
        SYMBOL_ARRAY_LIFT_UNARY = "__faber_rt_v1_array_lift_unary",
        // Scalar ASCII rendering of signed i64, returned as a NUL-terminated host-owned handle.
        SYMBOL_ASCII_I64 = "__faber_rt_v1_ascii_i64",
        // Fixed four-i64 template formatter, values in template argument order.
        SYMBOL_FORMAT_I64_I64_I64_I64 = "__faber_rt_v1_format_i64_i64_i64_i64",
        // Release host-owned resources associated with one opaque sermo stream handle.
        SYMBOL_SERMO_RELEASE_STORAGE = "__faber_rt_v1_sermo_release_storage",
        // `(extent: u64, chunk_entry: ptr, typed_arguments: ptr, result: ptr) -> void`.
        // Synchronous parallel dispatch of native chunks. The chunk entry is
        // `void(u64 first, u64 end, ptr typed_arguments, ptr result)`; it must
        // keep reads on launch snapshots and writes disjoint between chunks.
        SYMBOL_NATIVE_LANES = "__faber_rt_v1_native_lanes",
        // `(ctx, bindings: ptr, count: u64) -> ptr_result`: validate dense numeric
        // tensor bindings, retain launch-start reads, and stage private outputs.
        SYMBOL_NATIVE_TENSORS_PREPARE = "__faber_rt_v1_native_tensors_prepare",
        // `(invocation, ordinal: u64, read_out: ptr, write_out: ptr) -> status`.
        // Resolve typed data pointers once per chunk, never per element.
        SYMBOL_NATIVE_TENSORS_DATA = "__faber_rt_v1_native_tensors_data",
        // `(ctx, invocation, status: i32) -> status`: consume a joined launch;
        // publish all staged outputs only on success, otherwise discard them.
        SYMBOL_NATIVE_TENSORS_FINISH = "__faber_rt_v1_native_tensors_finish",
        // `(ctx, value: i64, suffix: ptr, length: i64, unsigned_slot: i8) -> !`:
        // report a failed implicit integer store (`error: <value><suffix>`, adding
        // the unsigned-slot note when `value < 0 && unsigned_slot != 0`) and exit 70.
        SYMBOL_TRAP_STORE = "__faber_rt_v1_trap_store",
        // `(ctx, low: i64, high: i64, suffix: ptr, length: i64, unsigned_slot: i8) -> !`:
        // wide (`i128` split into `(low, high)`) variant of `SYMBOL_TRAP_STORE`.
        SYMBOL_TRAP_STORE_WIDE = "__faber_rt_v1_trap_store_wide",
        // `(ctx, value: f64, suffix: ptr, length: i64) -> !`:
        // report a failed trapping-float store (`error: <display_fractus(value)><suffix>`)
        // and exit 70.
        SYMBOL_TRAP_FLOAT_STORE = "__faber_rt_v1_trap_float_store",
        // `(ctx, value: f64, suffix: ptr, length: i64, narrow: i8) -> ptr`:
        // format a recoverable ranged-float store failure (`FormatFloat(..., 'g', -1, bits)`)
        // concatenated with `suffix` into an arena-owned text handle.
        SYMBOL_FLOAT_STORE_MESSAGE = "__faber_rt_v1_float_store_message",
        // `(ctx, text: ptr, length: i64) -> i32`: emit generated `--help` text when
        // captured arguments request `-h` / `--help` before `--`.
        SYMBOL_CLI_HELP = "__faber_rt_v1_cli_help",
        // `(ctx, descriptor: ptr, length: i64) -> i64`: select subcommand index from
        // the compiler's native CLI dispatch descriptor.
        SYMBOL_CLI_DISPATCH = "__faber_rt_v1_cli_dispatch",
        // `(ctx, descriptor: ptr, length: i64) -> ptr`: parse captured argv into an
        // arena-owned runtime record for the program's CLI entry.
        SYMBOL_CLI_ENTRY_RECORD = "__faber_rt_v1_cli_entry_record",
        // `(ctx, descriptor: ptr, length: i64) -> ptr`: parse captured argv after
        // consuming the selected subcommand token.
        SYMBOL_CLI_SUBCOMMAND_RECORD = "__faber_rt_v1_cli_subcommand_record",
        // `(ctx, record: ptr, slot: i64) -> i32`: CLIF cell tag at sorted field `slot`.
        SYMBOL_CLI_RECORD_FIELD_TAG = "__faber_rt_v1_cli_record_field_tag",
        // `(ctx, record: ptr, slot: i64) -> i64`: raw cell bits at sorted field `slot`.
        SYMBOL_CLI_RECORD_FIELD_BITS = "__faber_rt_v1_cli_record_field_bits",
        // `(ctx, record: ptr, slot: i64) -> i32`: inner tag if `TAG_OPT` present, else `-1`.
        SYMBOL_CLI_RECORD_FIELD_OPT_TAG = "__faber_rt_v1_cli_record_field_opt_tag",
        // `(ctx, record: ptr, slot: i64) -> i64`: inner bits if `TAG_OPT` present, else `0`.
        SYMBOL_CLI_RECORD_FIELD_OPT_BITS = "__faber_rt_v1_cli_record_field_opt_bits",
        // `(ctx, record: ptr, slot: i64) -> ptr`: materialize a `TAG_LIST` of byte cells
        // into an arena-owned length-prefixed bytes handle.
        SYMBOL_CLI_RECORD_FIELD_BYTES = "__faber_rt_v1_cli_record_field_bytes",
        // `(ctx, record: ptr, slot: i64, elem_kind: i32) -> ptr`: wrap a `TAG_LIST`
        // cell into an arena-owned `*mut RtArray`.
        SYMBOL_CLI_RECORD_FIELD_ARRAY = "__faber_rt_v1_cli_record_field_array",
        // `(ctx, route: ptr, args: ptr) -> ptr`: dispatch a `faber-leaf` route via
        // `sermo` and return the materialized boxed `Present` (null on nihil/fault).
        SYMBOL_PROVIDER_CALL = "__faber_rt_v1_provider_call",
        // `(ctx, route: ptr, args: ptr, fallback: ptr) -> ptr`: dispatch a `faber-leaf`
        // route and materialize its reply as a text handle.
        SYMBOL_PROVIDER_CALL_TEXT_OR = "__faber_rt_v1_provider_call_text_or",
        // `(ctx, route: ptr, args: ptr, fallback: i64) -> i64`: dispatch a `faber-leaf`
        // route and materialize its reply as a signed 64-bit integer.
        SYMBOL_PROVIDER_CALL_I64_OR = "__faber_rt_v1_provider_call_i64_or",
        // `(ctx, route: ptr, args: ptr, fallback: f64) -> f64`: dispatch a `faber-leaf`
        // route and materialize its reply as a 64-bit float.
        SYMBOL_PROVIDER_CALL_F64_OR = "__faber_rt_v1_provider_call_f64_or",
        // `(ctx, route: ptr, args: ptr, fallback: i8) -> i8`: dispatch a `faber-leaf`
        // route and materialize its reply as a boolean byte (`0` or `1`).
        SYMBOL_PROVIDER_CALL_I1_OR = "__faber_rt_v1_provider_call_i1_or",
        // Collection, text, format-spec, char-classification, and arena-box helpers for
        // `radix-lir-lower` (appended after existing rows to preserve fingerprint order).
        SYMBOL_ARENA_ALLOC = "__faber_rt_v1_arena_alloc",
        SYMBOL_ARRAY_APPEND_IMM = "__faber_rt_v1_array_append_imm",
        SYMBOL_ARRAY_REVERSE_IN_PLACE = "__faber_rt_v1_array_reverse_in_place",
        SYMBOL_ARRAY_OPT_OUT = "__faber_rt_v1_array_opt_out",
        SYMBOL_ARRAY_COMPARE = "__faber_rt_v1_array_compare",
        SYMBOL_ARRAY_EQ = "__faber_rt_v1_array_eq",
        SYMBOL_MAP_GET_OPT_OUT = "__faber_rt_v1_map_get_opt_out",
        SYMBOL_TEXT_BYTE_LEN = "__faber_rt_v1_text_byte_len",
        SYMBOL_TEXT_INDEX = "__faber_rt_v1_text_index",
        SYMBOL_TEXT_INDEX_OPT = "__faber_rt_v1_text_index_opt",
        SYMBOL_TEXT_SLICE_FROM = "__faber_rt_v1_text_slice_from",
        SYMBOL_TEXT_SLICE_BYTES = "__faber_rt_v1_text_slice_bytes",
        SYMBOL_TEXT_FIND = "__faber_rt_v1_text_find",
        SYMBOL_TEXT_CMP = "__faber_rt_v1_text_cmp",
        SYMBOL_TEXT_CHARS = "__faber_rt_v1_text_chars",
        SYMBOL_TEXT_BYTES_LIST = "__faber_rt_v1_text_bytes_list",
        SYMBOL_TEXT_WIDE = "__faber_rt_v1_text_wide",
        SYMBOL_TEXT_PARSE_I64_STATUS = "__faber_rt_v1_text_parse_i64_status",
        SYMBOL_TEXT_PARSE_U64_STATUS = "__faber_rt_v1_text_parse_u64_status",
        SYMBOL_TEXT_PARSE_F64_STATUS = "__faber_rt_v1_text_parse_f64_status",
        SYMBOL_FORMAT_INT_SPEC = "__faber_rt_v1_format_int_spec",
        SYMBOL_FORMAT_FLOAT_SPEC = "__faber_rt_v1_format_float_spec",
        SYMBOL_FORMAT_TEXT_SPEC = "__faber_rt_v1_format_text_spec",
        SYMBOL_CHAR_CLASS = "__faber_rt_v1_char_class",
        SYMBOL_READ_ALL = "__faber_rt_v1_read_all",
        SYMBOL_POW_F64 = "__faber_rt_v1_pow_f64",
        SYMBOL_TEXT_DUPLICATE = "__faber_rt_v1_text_duplicate",
        SYMBOL_ARRAY_DUPLICATE = "__faber_rt_v1_array_duplicate",
        SYMBOL_MAP_DUPLICATE = "__faber_rt_v1_map_duplicate",
        SYMBOL_TEXT_FROM_BYTES = "__faber_rt_v1_text_from_bytes",
        SYMBOL_BYTES_FROM_TEXT = "__faber_rt_v1_bytes_from_text",
        SYMBOL_TEXT_FROM_ASCII = "__faber_rt_v1_text_from_ascii",
        SYMBOL_ASCII_FROM_TEXT = "__faber_rt_v1_ascii_from_text",
        SYMBOL_ARRAY_SUM_F64 = "__faber_rt_v1_array_sum_f64",
        // Regex, match, set, ledger, and container parity helpers for `radix-lir-lower`.
        SYMBOL_LAST_REGEX_ERROR = "__faber_rt_v1_last_regex_error",
        SYMBOL_SET_ALGEBRA = "__faber_rt_v1_set_algebra",
        SYMBOL_SET_SUBSET = "__faber_rt_v1_set_subset",
        SYMBOL_SET_DISJOINT = "__faber_rt_v1_set_disjoint",
        SYMBOL_SET_DUPLICATE = "__faber_rt_v1_set_duplicate",
        SYMBOL_LEDGER_NEW = "__faber_rt_v1_ledger_new",
        SYMBOL_MAP_EQ = "__faber_rt_v1_map_eq",
        SYMBOL_LEDGER_EQ = "__faber_rt_v1_ledger_eq",
        SYMBOL_MAP_TEXT = "__faber_rt_v1_map_text",
        SYMBOL_LIST_TO_SET = "__faber_rt_v1_list_to_set",
        SYMBOL_BOUNDED_ARRAY_TRAP = "__faber_rt_v1_bounded_range_trap",
        // Fixed-width wide integer (`signed[129..=65535]`, `unsigned[129..=65535]`) and
        // wide raw-bits (`bits[65..=65535]`) helpers backed by inline `WideLimbsHeader`
        // stack slots (`8 + ceil(bits / 64) * 8` bytes, 8-byte aligned).
        SYMBOL_WIDE_LIMBS_COPY = "__faber_rt_v1_wide_limbs_copy",
        SYMBOL_WIDE_LIMBS_FROM_I64 = "__faber_rt_v1_wide_limbs_from_i64",
        SYMBOL_WIDE_LIMBS_FROM_U64 = "__faber_rt_v1_wide_limbs_from_u64",
        SYMBOL_WIDE_LIMBS_FROM_I128 = "__faber_rt_v1_wide_limbs_from_i128",
        SYMBOL_WIDE_LIMBS_FROM_DEC = "__faber_rt_v1_wide_limbs_from_dec",
        SYMBOL_WIDE_LIMBS_BINOP = "__faber_rt_v1_wide_limbs_binop",
        SYMBOL_WIDE_LIMBS_UNOP = "__faber_rt_v1_wide_limbs_unop",
        SYMBOL_WIDE_BITS_BINOP = "__faber_rt_v1_wide_bits_binop",
        SYMBOL_WIDE_BITS_NOT = "__faber_rt_v1_wide_bits_not",
        SYMBOL_WIDE_BITS_SHIFT = "__faber_rt_v1_wide_bits_shift",
        SYMBOL_WIDE_LIMBS_REINTERPRET = "__faber_rt_v1_wide_limbs_reinterpret",
        SYMBOL_WIDE_LIMBS_STORE = "__faber_rt_v1_wide_limbs_store",
        SYMBOL_WIDE_LIMBS_TO_NARROW_STORE = "__faber_rt_v1_wide_limbs_to_narrow_store",
        SYMBOL_WIDE_LIMBS_CMP = "__faber_rt_v1_wide_limbs_cmp",
        SYMBOL_WIDE_LIMBS_CMP_FLOAT = "__faber_rt_v1_wide_limbs_cmp_float",
        SYMBOL_WIDE_LIMBS_TEXT = "__faber_rt_v1_wide_limbs_text",
        SYMBOL_WIDE_LIMBS_FORMAT = "__faber_rt_v1_wide_limbs_format",
        SYMBOL_WIDE_LIMBS_TO_FLOAT = "__faber_rt_v1_wide_limbs_to_float",
        SYMBOL_WIDE_LIMBS_FROM_FLOAT = "__faber_rt_v1_wide_limbs_from_float",
        SYMBOL_WIDE_LIMBS_PARSE = "__faber_rt_v1_wide_limbs_parse",
        SYMBOL_WIDE_HI = "__faber_rt_v1_wide_hi",
        SYMBOL_PARSE_STATUS = "__faber_rt_v1_parse_status",
        // Extended numeric helpers (`inf`, `decimal`, `rational`, `complex`,
        // `f16`/`bf16`/parameterized floats, and `interval`) for `radix-lir-lower`
        // (appended after existing rows to preserve fingerprint order).
        SYMBOL_NUMERIC_PARSE_STATUS = "__faber_rt_v1_numeric_parse_status",
        SYMBOL_INF_DIGITS = "__faber_rt_v1_inf_digits",
        SYMBOL_INF_TO_INT = "__faber_rt_v1_inf_to_int",
        SYMBOL_INF_TO_U64 = "__faber_rt_v1_inf_to_u64",
        SYMBOL_INF_FLOAT = "__faber_rt_v1_inf_float",
        SYMBOL_INF_DEC_COMPARE = "__faber_rt_v1_inf_dec_compare",
        SYMBOL_INF_APPROX_EQ = "__faber_rt_v1_inf_approx_eq",
        SYMBOL_INF_NEGATIVE = "__faber_rt_v1_inf_negative",
        SYMBOL_INF_PACK = "__faber_rt_v1_inf_pack",
        SYMBOL_INF_FROM_DEC = "__faber_rt_v1_inf_from_dec",
        SYMBOL_INF_FROM_BYTES = "__faber_rt_v1_inf_from_bytes",
        SYMBOL_INF_TO_BYTES = "__faber_rt_v1_inf_to_bytes",
        SYMBOL_INF_BOX = "__faber_rt_v1_inf_box",
        SYMBOL_INF_UNBOX = "__faber_rt_v1_inf_unbox",
        SYMBOL_INF_TRAP_STORE = "__faber_rt_v1_inf_trap_store",
        SYMBOL_INF_LIST_SUM = "__faber_rt_v1_inf_list_sum",
        SYMBOL_DEC_INT = "__faber_rt_v1_dec_int",
        SYMBOL_DEC_STORED = "__faber_rt_v1_dec_stored",
        SYMBOL_DEC_STORED_SCALED = "__faber_rt_v1_dec_stored_scaled",
        SYMBOL_DEC_BINARY = "__faber_rt_v1_dec_binary",
        SYMBOL_DEC_NEG = "__faber_rt_v1_dec_neg",
        SYMBOL_DEC_SQRT = "__faber_rt_v1_dec_sqrt",
        SYMBOL_DEC_COMPARE = "__faber_rt_v1_dec_compare",
        SYMBOL_DEC_FLOAT_COMPARE = "__faber_rt_v1_dec_float_compare",
        SYMBOL_DEC_TEXT = "__faber_rt_v1_dec_text",
        SYMBOL_DEC_STORE = "__faber_rt_v1_dec_store",
        SYMBOL_DEC_STORE_WS = "__faber_rt_v1_dec_store_ws",
        SYMBOL_DEC_TRAP_STORE = "__faber_rt_v1_dec_trap_store",
        SYMBOL_DEC_CELL = "__faber_rt_v1_dec_cell",
        SYMBOL_DEC_CELL_WS = "__faber_rt_v1_dec_cell_ws",
        SYMBOL_DEC_FROM_INT = "__faber_rt_v1_dec_from_int",
        SYMBOL_DEC_FROM_INT_WS = "__faber_rt_v1_dec_from_int_ws",
        SYMBOL_DEC_FROM_FLOAT = "__faber_rt_v1_dec_from_float",
        SYMBOL_DEC_FROM_FLOAT_WS = "__faber_rt_v1_dec_from_float_ws",
        SYMBOL_DEC_FROM_TEXT = "__faber_rt_v1_dec_from_text",
        SYMBOL_DEC_FROM_TEXT_WS = "__faber_rt_v1_dec_from_text_ws",
        SYMBOL_DEC_TO_BITS_WS = "__faber_rt_v1_dec_to_bits_ws",
        SYMBOL_DEC_FROM_BITS_WS = "__faber_rt_v1_dec_from_bits_ws",
        SYMBOL_DEC_TO_FLOAT = "__faber_rt_v1_dec_to_float",
        SYMBOL_DEC_TO_INT = "__faber_rt_v1_dec_to_int",
        SYMBOL_DEC_LIST_SUM = "__faber_rt_v1_dec_list_sum",
        SYMBOL_INT_FLOAT_COMPARE = "__faber_rt_v1_int_float_compare",
        SYMBOL_RATIONAL_NEW = "__faber_rt_v1_rational_new",
        SYMBOL_RATIONAL_FROM_TEXTS = "__faber_rt_v1_rational_from_texts",
        SYMBOL_RATIONAL_PARSE = "__faber_rt_v1_rational_parse",
        SYMBOL_RATIONAL_NUMERATOR = "__faber_rt_v1_rational_numerator",
        SYMBOL_RATIONAL_DENOMINATOR = "__faber_rt_v1_rational_denominator",
        SYMBOL_RATIONAL_UNARY = "__faber_rt_v1_rational_unary",
        SYMBOL_RATIONAL_BINARY = "__faber_rt_v1_rational_binary",
        SYMBOL_RATIONAL_COMPARE = "__faber_rt_v1_rational_compare",
        SYMBOL_RATIONAL_TEXT = "__faber_rt_v1_rational_text",
        SYMBOL_RATIONAL_TO_FLOAT = "__faber_rt_v1_rational_to_float",
        SYMBOL_RATIONAL_FROM_INF = "__faber_rt_v1_rational_from_inf",
        SYMBOL_COMPLEX_NEW = "__faber_rt_v1_complex_new",
        SYMBOL_COMPLEX_RE = "__faber_rt_v1_complex_re",
        SYMBOL_COMPLEX_IM = "__faber_rt_v1_complex_im",
        SYMBOL_COMPLEX_ABS = "__faber_rt_v1_complex_abs",
        SYMBOL_COMPLEX_UNARY = "__faber_rt_v1_complex_unary",
        SYMBOL_COMPLEX_BINARY = "__faber_rt_v1_complex_binary",
        SYMBOL_COMPLEX_CMP = "__faber_rt_v1_complex_cmp",
        SYMBOL_COMPLEX_TO_TEXT = "__faber_rt_v1_complex_to_text",
        SYMBOL_COMPLEX_FROM_BYTES = "__faber_rt_v1_complex_from_bytes",
        SYMBOL_COMPLEX_TO_BYTES = "__faber_rt_v1_complex_to_bytes",
        SYMBOL_COMPLEX_LIST_FROM_BYTES = "__faber_rt_v1_complex_list_from_bytes",
        SYMBOL_COMPLEX_LIST_TO_BYTES = "__faber_rt_v1_complex_list_to_bytes",
        SYMBOL_COMPLEX_LIST_REFORMAT = "__faber_rt_v1_complex_list_reformat",
        SYMBOL_F16_TO_BITS = "__faber_rt_v1_f16_to_bits",
        SYMBOL_F16_FROM_BITS = "__faber_rt_v1_f16_from_bits",
        SYMBOL_PARAM_FLOAT_ROUND = "__faber_rt_v1_param_float_round",
        SYMBOL_PARAM_FLOAT_SATURATING_ROUND = "__faber_rt_v1_param_float_saturating_round",
        SYMBOL_PARAM_FLOAT_TO_BITS = "__faber_rt_v1_param_float_to_bits",
        SYMBOL_PARAM_FLOAT_FROM_BITS = "__faber_rt_v1_param_float_from_bits",
        SYMBOL_FLOAT_LDEXP = "__faber_rt_v1_float_ldexp",
        SYMBOL_FLOAT_FMA = "__faber_rt_v1_float_fma",
        SYMBOL_INTERVAL_COMBINE = "__faber_rt_v1_interval_combine",
        SYMBOL_INTERVAL_RELATION = "__faber_rt_v1_interval_relation",
        SYMBOL_INTERVAL_QUERY = "__faber_rt_v1_interval_query",
        SYMBOL_INTERVAL_START = "__faber_rt_v1_interval_start",
        SYMBOL_INTERVAL_END = "__faber_rt_v1_interval_end",
        SYMBOL_INTERVAL_STEP = "__faber_rt_v1_interval_step",
        SYMBOL_INTERVAL_INCLUSIVE = "__faber_rt_v1_interval_inclusive",
        SYMBOL_INTERVAL_TEXT = "__faber_rt_v1_interval_text",
        // Execution-model lifecycle helpers: recursion depth, child arenas,
        // resumable producers (lazy generators), and eligibility scopes.
        SYMBOL_CALL_ENTER = "__faber_rt_v1_call_enter",
        SYMBOL_CALL_LEAVE = "__faber_rt_v1_call_leave",
        SYMBOL_ARENA_ENTER = "__faber_rt_v1_arena_enter",
        SYMBOL_ARENA_DETACH = "__faber_rt_v1_arena_detach",
        SYMBOL_ARENA_PROMOTE = "__faber_rt_v1_arena_promote",
        SYMBOL_ARENA_RELEASE = "__faber_rt_v1_arena_release",
        SYMBOL_PRODUCER_START = "__faber_rt_v1_producer_start",
        SYMBOL_PRODUCER_NEXT = "__faber_rt_v1_producer_next",
        SYMBOL_PRODUCER_YIELD = "__faber_rt_v1_producer_yield",
        SYMBOL_PRODUCER_FAIL = "__faber_rt_v1_producer_fail",
        SYMBOL_PRODUCER_FINISH = "__faber_rt_v1_producer_finish",
        SYMBOL_ELIGIBILITY_ENTER = "__faber_rt_v1_eligibility_enter",
        SYMBOL_ELIGIBILITY_EXIT = "__faber_rt_v1_eligibility_exit",
        // `(ctx, t_ptr, t_len, f_ptr, f_len, n_ptr, n_len, u_ptr, u_len) -> ()`:
        // install the entry's localized display tokens (`true`/`false`/`none`/`tuple`)
        // on the active arena.
        SYMBOL_SET_DISPLAY_TOKENS = "__faber_rt_v1_set_display_tokens",
        // Display formatting helpers for `radix-lir-lower` (`faber-rt-v1` facade over
        // existing `runtime/clif` display entry points).
        SYMBOL_TEXT_BITS = "__faber_rt_v1_text_bits",
        SYMBOL_TEXT_F32 = "__faber_rt_v1_text_f32",
        SYMBOL_TEXT_NONE = "__faber_rt_v1_text_none",
        SYMBOL_TEXT_TUPLE_PREFIX = "__faber_rt_v1_text_tuple_prefix",
        SYMBOL_TEXT_DEBUG = "__faber_rt_v1_text_debug",
        SYMBOL_VALOR_DISPLAY = "__faber_rt_v1_valor_display",
        SYMBOL_SERMO_TEXT = "__faber_rt_v1_sermo_text",
        SYMBOL_FORMAT_DEC_SPEC = "__faber_rt_v1_format_dec_spec",
        SYMBOL_FORMAT_INF_SPEC = "__faber_rt_v1_format_inf_spec",
        SYMBOL_CONVERSION_FAULT_TEXT = "__faber_rt_v1_conversion_fault_text",
        // Status-indexed conversion trap and wide integer list sum helpers.
        SYMBOL_TRAP_CONVERSION_STATUS = "__faber_rt_v1_trap_conversion_status",
        SYMBOL_ARRAY_SUM_WIDE = "__faber_rt_v1_array_sum_wide",
        // Local `@answer` / `@ad` sermo handlers, fault crossing, and checked integer reply.
        SYMBOL_SERMO_OPEN_HANDLER = "__faber_rt_v1_sermo_open_handler",
        SYMBOL_SERMO_SET_HANDLER_REPLY = "__faber_rt_v1_sermo_set_handler_reply",
        SYMBOL_SERMO_SET_HANDLER_ERROR = "__faber_rt_v1_sermo_set_handler_error",
        SYMBOL_SERMO_FAILED = "__faber_rt_v1_sermo_failed",
        SYMBOL_SERMO_FAULT_RECORD = "__faber_rt_v1_sermo_fault_record",
        SYMBOL_SERMO_FAULT_MESSAGE = "__faber_rt_v1_sermo_fault_message",
        SYMBOL_SERMO_MATERIALIZE_INTEGER = "__faber_rt_v1_sermo_materialize_integer",
        SYMBOL_SERMO_INTEGER_STATUS = "__faber_rt_v1_sermo_integer_status",
        // Scalar math intrinsics and approximate integer comparison.
        SYMBOL_MATH_F64 = "__faber_rt_v1_math_f64",
        SYMBOL_FLOAT_ATAN2 = "__faber_rt_v1_float_atan2",
        SYMBOL_FLOAT_HYPOT = "__faber_rt_v1_float_hypot",
        SYMBOL_FLOAT_REM = "__faber_rt_v1_float_rem",
        SYMBOL_FLOAT_SINCOS = "__faber_rt_v1_float_sincos",
        SYMBOL_APPROX_INT = "__faber_rt_v1_approx_int",
        // Text interval windowing and checked unsigned 64-bit array sum.
        SYMBOL_TEXT_RANGE = "__faber_rt_v1_text_range",
        SYMBOL_ARRAY_SUM_U64 = "__faber_rt_v1_array_sum_u64",
        // Single-scalar codepoint extraction (`via code` conversion).
        SYMBOL_CHAR_CODE = "__faber_rt_v1_char_code",
        // Instant construction, epoch conversion, comparison, and boxing helpers.
        SYMBOL_INSTANS_FROM_EPOCH = "__faber_rt_v1_instans_from_epoch",
        SYMBOL_INSTANS_EPOCH = "__faber_rt_v1_instans_epoch",
        SYMBOL_INSTANS_COMPARE = "__faber_rt_v1_instans_compare",
        SYMBOL_INSTANS_BOX = "__faber_rt_v1_instans_box",
        // Conversation (`sermo`) list/bytes materialization and directional channel ops.
        SYMBOL_SERMO_MATERIALIZE_STRS = "__faber_rt_v1_sermo_materialize_strs",
        SYMBOL_SERMO_MATERIALIZE_BYTES = "__faber_rt_v1_sermo_materialize_bytes",
        SYMBOL_SERMO_SEND = "__faber_rt_v1_sermo_send",
        SYMBOL_SERMO_FLUSH = "__faber_rt_v1_sermo_flush",
        SYMBOL_SERMO_FINISH = "__faber_rt_v1_sermo_finish",
        SYMBOL_SERMO_CLOSE = "__faber_rt_v1_sermo_close",
        SYMBOL_SERMO_CLOSE_FAILED = "__faber_rt_v1_sermo_close_failed",
        SYMBOL_SERMO_CLOSE_ERROR = "__faber_rt_v1_sermo_close_error",
        SYMBOL_SERMO_RECEIVE = "__faber_rt_v1_sermo_receive",
        SYMBOL_SERMO_ROUTE = "__faber_rt_v1_sermo_route",
        SYMBOL_SERMO_ID = "__faber_rt_v1_sermo_id",
        // Core CPU tensor facade over `runtime/clif/src/tensor*.rs` (arena-pinned
        // handles, `RtArray` list carriers, and length-prefixed byte buffers).
        SYMBOL_TENSOR_EMPTY = "__faber_rt_v1_tensor_empty",
        SYMBOL_TENSOR_CREATE_LANES = "__faber_rt_v1_tensor_create_lanes",
        SYMBOL_TENSOR_FROM_FLAT_CELLS = "__faber_rt_v1_tensor_from_flat_cells",
        SYMBOL_TENSOR_FROM_BYTES = "__faber_rt_v1_tensor_from_bytes",
        SYMBOL_TENSOR_TO_BYTES = "__faber_rt_v1_tensor_to_bytes",
        SYMBOL_TENSOR_UNBACKED_SEED = "__faber_rt_v1_tensor_unbacked_seed",
        SYMBOL_TENSOR_DUPLICATE = "__faber_rt_v1_tensor_duplicate",
        SYMBOL_TENSOR_EXPAND = "__faber_rt_v1_tensor_expand",
        SYMBOL_TENSOR_EXTENT = "__faber_rt_v1_tensor_extent",
        SYMBOL_TENSOR_SHAPE_CHECK = "__faber_rt_v1_tensor_shape_check",
        SYMBOL_TENSOR_SHAPE_SIZE = "__faber_rt_v1_tensor_shape_size",
        SYMBOL_TENSOR_GET_OPT = "__faber_rt_v1_tensor_get_opt",
        SYMBOL_TENSOR_INDEX = "__faber_rt_v1_tensor_index",
        SYMBOL_TENSOR_INDEX_UNCHECKED = "__faber_rt_v1_tensor_index_unchecked",
        SYMBOL_TENSOR_SET_INDEX_UNCHECKED = "__faber_rt_v1_tensor_set_index_unchecked",
        SYMBOL_TENSOR_STORE = "__faber_rt_v1_tensor_store",
        SYMBOL_TENSOR_SLICE_ND = "__faber_rt_v1_tensor_slice_nd",
        SYMBOL_TENSOR_ROWS = "__faber_rt_v1_tensor_rows",
        SYMBOL_TENSOR_FILL_ROW = "__faber_rt_v1_tensor_fill_row",
        SYMBOL_TENSOR_SLICE_VIEW_COPY_INTO = "__faber_rt_v1_tensor_slice_view_copy_into",
        SYMBOL_TENSOR_ARITHMETIC = "__faber_rt_v1_tensor_arithmetic",
        SYMBOL_TENSOR_LIFT = "__faber_rt_v1_tensor_lift",
        SYMBOL_TENSOR_SHAPED_COMPARE = "__faber_rt_v1_tensor_shaped_compare",
        SYMBOL_TENSOR_FMA = "__faber_rt_v1_tensor_fma",
        SYMBOL_TENSOR_SELECT = "__faber_rt_v1_tensor_select",
        SYMBOL_TENSOR_SHIFT = "__faber_rt_v1_tensor_shift",
        SYMBOL_TENSOR_LDEXP_SCALAR = "__faber_rt_v1_tensor_ldexp_scalar",
        SYMBOL_TENSOR_LDEXP_TENSOR = "__faber_rt_v1_tensor_ldexp_tensor",
        SYMBOL_TENSOR_MAP = "__faber_rt_v1_tensor_map",
        SYMBOL_TENSOR_MAP2 = "__faber_rt_v1_tensor_map2",
        SYMBOL_TENSOR_METHOD = "__faber_rt_v1_tensor_method",
        SYMBOL_TENSOR_EXTREMUM = "__faber_rt_v1_tensor_extremum",
        SYMBOL_TENSOR_TOPK = "__faber_rt_v1_tensor_topk",
        SYMBOL_TENSOR_LIMES_BUILTIN = "__faber_rt_v1_tensor_limes_builtin",
        SYMBOL_TENSOR_NARROW_CHECKED = "__faber_rt_v1_tensor_narrow_checked",
        SYMBOL_TENSOR_NARROW_FAILURE = "__faber_rt_v1_tensor_narrow_failure",
        SYMBOL_TENSOR_FLAT_FAILURE = "__faber_rt_v1_tensor_flat_failure",
        SYMBOL_TENSOR_SCALED_CONTRACTION = "__faber_rt_v1_tensor_scaled_contraction",
        SYMBOL_TENSOR_ROUTED_CONTRACTION = "__faber_rt_v1_tensor_routed_contraction",
        SYMBOL_SPARSE_NONZERO_COUNT = "__faber_rt_v1_sparse_nonzero_count",
        SYMBOL_TENSOR_WHOLE_EQ = "__faber_rt_v1_tensor_whole_eq",
        SYMBOL_TENSOR_FORMAT = "__faber_rt_v1_tensor_format",
        // Nominal `valor` struct boxing, identity check, and field-ledger extraction.
        SYMBOL_VALOR_STRUCT_FROM_LEDGER = "__faber_rt_v1_valor_struct_from_ledger",
        SYMBOL_VALOR_IS_GENUS_OR_MAP = "__faber_rt_v1_valor_is_genus_or_map",
        SYMBOL_VALOR_GET_STRUCT_MAP_OR = "__faber_rt_v1_valor_get_struct_map_or",
        // 4 KiB page-aligned buffer (`pages[N]`) facade over `runtime/clif/src/pages.rs`.
        SYMBOL_PAGES_ZERO = "__faber_rt_v1_pages_zero",
        SYMBOL_PAGES_CLONE = "__faber_rt_v1_pages_clone",
        SYMBOL_PAGES_EQ = "__faber_rt_v1_pages_eq",
        SYMBOL_PAGES_BITOP = "__faber_rt_v1_pages_bitop",
        SYMBOL_PAGES_GET = "__faber_rt_v1_pages_get",
        SYMBOL_PAGES_TO_W32_LIST = "__faber_rt_v1_pages_to_w32_list",
        SYMBOL_PAGES_FROM_W32_LIST = "__faber_rt_v1_pages_from_w32_list",
        SYMBOL_PAGES_TO_B32_LIST = "__faber_rt_v1_pages_to_b32_list",
        SYMBOL_PAGES_FROM_B32_LIST = "__faber_rt_v1_pages_from_b32_list",
        SYMBOL_PAGES_TO_B8_LIST = "__faber_rt_v1_pages_to_b8_list",
        SYMBOL_PAGES_FROM_B8_LIST = "__faber_rt_v1_pages_from_b8_list",
        SYMBOL_PAGES_TO_BYTES = "__faber_rt_v1_pages_to_bytes",
        SYMBOL_PAGES_FROM_BYTES = "__faber_rt_v1_pages_from_bytes",
        SYMBOL_PAGES_FORMAT = "__faber_rt_v1_pages_format",
        // Row-major register matrix facade over `runtime/clif/src/values.rs`.
        SYMBOL_MATRIX_NEW = "__faber_rt_v1_matrix_new",
        SYMBOL_MATRIX_GET = "__faber_rt_v1_matrix_get",
        SYMBOL_MATRIX_SET = "__faber_rt_v1_matrix_set",
        SYMBOL_MATRIX_EQ = "__faber_rt_v1_matrix_eq",
        SYMBOL_MATRIX_COMPARE = "__faber_rt_v1_matrix_compare",
        SYMBOL_MATRIX_FORMAT = "__faber_rt_v1_matrix_format",
        SYMBOL_MATRIX_DUPLICATE = "__faber_rt_v1_matrix_duplicate",
        // Unsigned 64-bit dynamic value boxing and checked extraction.
        SYMBOL_VALOR_U64 = "__faber_rt_v1_valor_u64",
        SYMBOL_VALOR_GET_U64_OR = "__faber_rt_v1_valor_get_u64_or",
    }
}

/// Discriminants for `__faber_rt_v1_arena_promote(arena, child, kind, bits)`.
pub const PROMOTE_KIND_PASSTHROUGH: i32 = 0;
pub const PROMOTE_KIND_TEXT: i32 = 1;
pub const PROMOTE_KIND_BYTES: i32 = 2;
pub const PROMOTE_KIND_ARRAY: i32 = 3;
pub const PROMOTE_KIND_MAP: i32 = 4;
pub const PROMOTE_KIND_LEDGER: i32 = 5;
pub const PROMOTE_KIND_SET: i32 = 6;
pub const PROMOTE_KIND_REGEX: i32 = 7;
pub const PROMOTE_KIND_MATCH: i32 = 8;
pub const PROMOTE_KIND_VALUE: i32 = 9;
pub const PROMOTE_KIND_INSTANS: i32 = 10;

// Genus extraction needs named fields because the dynamic table has no physical struct offsets.
// SYMBOL_VALOR_GET_GENUS receives parallel arrays in declaration order: UTF-8 names, VALUE_KIND_*
// codes, one-byte FaberRtGenusFieldPolicyV1 flags, and pre-seeded typed output slots. A missing
// mandatory key fails extraction; a missing defaultable key keeps the emitter's construction seed
// (declared default or an implicit zero/nihil). Present but nonconvertible fields still fail, and
// extra table keys are ignored. SYMBOL_VALOR_GENUS boxes fields using names, kinds, and input
// slots; only extraction needs the policy flags and pre-seeded outputs. Boxing takes a genus-name
// text handle (null for the empty name), a field count, and parallel names/kinds/inputs arrays in
// declaration order, and returns a nominal struct carrier; it fails with a null return on a
// negative count, a null array or field name, a duplicate field name, or a kind outside the
// extractor's accepted set (VALUE_KIND_F16 and VALUE_KIND_OPTION_I64 are not extractable cells).
abi_enum_family! {
    GENUS_FIELD_POLICY_ROWS: type FaberRtGenusFieldPolicyV1 = u8 {
        // Require the key; zero is a real policy, not an absent descriptor.
        GENUS_FIELD_POLICY_MANDATORY = 0,
        // Keep the seeded output when the key is absent; do not mask a conversion failure.
        GENUS_FIELD_POLICY_DEFAULTABLE = 1,
    }
}

abi_enum_family! {
    INF_BINARY_OP_ROWS: type FaberRtInfBinaryOpV1 = u32 {
        // Exact signed arbitrary-precision addition.
        INF_BINARY_ADD = 0,
        // Exact signed arbitrary-precision subtraction.
        INF_BINARY_SUB = 1,
        // Exact signed arbitrary-precision multiplication.
        INF_BINARY_MUL = 2,
        // Floor division; a zero divisor is an operation failure.
        INF_BINARY_DIV = 3,
        // Floor remainder (the divisor's sign); a zero divisor is an operation failure.
        INF_BINARY_MOD = 4,
    }
}

// Rounding codes for SYMBOL_INF_FROM_FLOAT.
abi_enum_family! {
    INF_FLOAT_ROUNDING_ROWS: type FaberRtInfFloatRoundingV1 = u32 {
        // Round toward negative infinity.
        INF_FLOAT_ROUND_FLOOR = 0,
        // Round toward positive infinity.
        INF_FLOAT_ROUND_CEIL = 1,
        // Round to nearest integer, ties to even.
        INF_FLOAT_ROUND_HALF_EVEN = 2,
        // Round toward zero.
        INF_FLOAT_ROUND_TRUNC = 3,
    }
}

// Direction codes for SYMBOL_INF_SHIFT.
abi_enum_family! {
    INF_SHIFT_DIRECTION_ROWS: type FaberRtInfShiftDirectionV1 = u32 {
        // Arithmetic shift left, with exact Magnus result semantics.
        INF_SHIFT_LEFT = 0,
        // Arithmetic shift right, rounding negative values toward negative infinity.
        INF_SHIFT_RIGHT = 1,
    }
}

// FaberRtValueKindV1 selects how a cell is read or written. Pointer-carried kinds refine PTR for
// operations that need semantic conversion; they do not change pointer width. Zero is not a kind.
// I16 follows PTR despite its smaller width, so codes must not be regenerated from width order.
abi_enum_family! {
    VALUE_KIND_ROWS: type FaberRtValueKindV1 = u32 {
        // Logical boolean cell (stored as a byte by the host).
        VALUE_KIND_I1 = 1,
        // Signed 8-bit integer cell.
        VALUE_KIND_I8 = 2,
        // Signed 32-bit integer cell.
        VALUE_KIND_I32 = 3,
        // Signed 64-bit integer cell, including default-width numerus.
        VALUE_KIND_I64 = 4,
        // 32-bit floating-point cell; the supported gradient element kind.
        VALUE_KIND_F32 = 5,
        // 64-bit floating-point cell, including default-width fractus.
        VALUE_KIND_F64 = 6,
        // Opaque pointer cell; the kind alone does not identify the pointed-to payload.
        VALUE_KIND_PTR = 7,
        // Signed 16-bit integer cell.
        VALUE_KIND_I16 = 8,
        // Unsigned 8-bit integer cell.
        VALUE_KIND_U8 = 9,
        // Unsigned 16-bit integer cell.
        VALUE_KIND_U16 = 10,
        // Unsigned 32-bit integer cell.
        VALUE_KIND_U32 = 11,
        // Unsigned 64-bit integer cell.
        VALUE_KIND_U64 = 12,
        // 16-bit floating-point bit-pattern cell; availability depends on the operation.
        VALUE_KIND_F16 = 13,
        // Pointer-carried text descriptor, distinguished from a generic opaque pointer.
        VALUE_KIND_TEXT = 14,
        // Pointer-carried dynamic valor value.
        VALUE_KIND_VALOR = 15,
        // Pointer-carried optional i64; genus conversion recognizes null as absent.
        VALUE_KIND_OPTION_I64 = 16,
        // Pointer-carried precision-aware instant.
        VALUE_KIND_INSTANS = 17,
        // Pointer to a NUL-terminated ASCII payload, not a text slice descriptor.
        VALUE_KIND_ASCII = 18,
        // Pointer-carried arbitrary-precision Numerus (`Magnus`) handle.
        VALUE_KIND_MAGNUS = 19,
    }
}

abi_enum_family! {
    AD_VALUE_KIND_ROWS: type FaberRtAdValueKindV1 = i32 {
        // The route handler has no opener or returns vacuum.
        AD_VALUE_KIND_NONE = 0,
        // Signed 64-bit Faber numerus.
        AD_VALUE_KIND_I64 = 1,
        // 64-bit IEEE Faber fractus.
        AD_VALUE_KIND_F64 = 2,
        // Logical boolean (the LLVM callback carrier is i1).
        AD_VALUE_KIND_I1 = 3,
        // UTF-8 text, carried as a byte pointer and length.
        AD_VALUE_KIND_TEXT = 4,
        // A list, carried as an opaque pointer to the runtime's boxed Valor.
        AD_VALUE_KIND_LIST = 5,
    }
}

// Type tags identify concrete members of boxed interface/non-nullable union carriers, not their
// physical storage kinds. The compiler assigns tags; a host can compare them without reconstructing
// semantic types. Zero is reserved and is not a member tag. Nominal low bits use the definition
// numbering of the compiled program; these tags are not persistent cross-program identities.
/// Member tag for a default-width `numerus` value (the i64 carrier).
pub const TYPE_TAG_NUMERUS: u64 = 1;
/// Member tag for `textus`; the boxed payload contains its text handle.
pub const TYPE_TAG_TEXTUS: u64 = 2;
/// Member tag for `bivalens`; distinct from its physical [`VALUE_KIND_I1`] code.
pub const TYPE_TAG_BIVALENS: u64 = 3;
/// Member tag for a default-width `fractus` value (the f64 carrier).
pub const TYPE_TAG_FRACTUS: u64 = 4;
/// High-bit marker `ORed` with a nominal `struct`'s compiled-program `DefId` in the low 32 bits.
///
/// This is a tag-construction mask, not a complete nominal identity or a pointer ownership bit.
pub const TYPE_TAG_NOMINAL_FLAG: u64 = 1 << 63;
/// Member tag for a boxed `valor` value, not one of the `VALOR_CLASS_*` predicate codes.
pub const TYPE_TAG_VALOR: u64 = 5;
/// Member tag for `ignotum`, distinct from the reserved invalid tag zero.
pub const TYPE_TAG_IGNOTUM: u64 = 6;
/// Start of the sized-numeric tag range `0x100..=0x1ff`.
///
/// The compiler adds twice its width index and a numeric-family bit (0 for integer, 1 for float).
/// The plain i64 and f64 types keep [`TYPE_TAG_NUMERUS`] and [`TYPE_TAG_FRACTUS`] instead. The
/// width index is not a bit width or a [`FaberRtValueKindV1`] code; callers must use the compiler's
/// mapping.
pub const TYPE_TAG_SIZED_BASE: u64 = 0x100;
/// Marker `ORed` with an `enum` type's compiled-program `DefId` in the low 32 bits.
///
/// This identifies the enum type, not a variant ordinal. A struct-like variant uses its own nominal
/// definition identity and [`TYPE_TAG_NOMINAL_FLAG`] instead.
pub const TYPE_TAG_ENUM_FLAG: u64 = 1 << 62;

// Valor classes select dynamic-value predicates for `__faber_rt_v1_valor_is`. Unlike type tags, a
// class can accept several Valor variants. Origin metadata distinguishes a tensor from a plain list
// and a nominal genus from a plain table after boxing has erased that distinction.
/// Dynamic-value predicate class accepting only `Valor::Nihil`.
pub const VALOR_CLASS_NIHIL: u32 = 1;
/// Dynamic-value predicate class accepting only `Valor::Bivalens`.
pub const VALOR_CLASS_BIVALENS: u32 = 2;
/// Dynamic-value predicate class accepting both `Valor::Numerus` and `Valor::Magnus` integers.
pub const VALOR_CLASS_NUMERUS: u32 = 3;
/// Dynamic-value predicate class accepting only `Valor::Fractus`.
pub const VALOR_CLASS_FRACTUS: u32 = 4;
/// Dynamic-value predicate class accepting only `Valor::Textus`.
pub const VALOR_CLASS_TEXTUS: u32 = 5;
/// Dynamic-value predicate class accepting only `Valor::Octeti` byte sequences.
pub const VALOR_CLASS_OCTETI: u32 = 6;
/// Dynamic-value predicate class accepting `Valor::Lista` or `Valor::Octeti` without tensor origin.
///
/// A value whose recorded origin equals [`VALOR_ORIGIN_TENSOR`] is excluded.
pub const VALOR_CLASS_LISTA: u32 = 7;
/// Dynamic-value predicate class accepting `Valor::Tabula` without a nominal genus origin.
///
/// An absent origin is acceptable; an origin with [`TYPE_TAG_NOMINAL_FLAG`] set is not.
pub const VALOR_CLASS_TABULA: u32 = 8;
/// Dynamic-value predicate class accepting only `Valor::Instans`.
pub const VALOR_CLASS_INSTANS: u32 = 9;
/// Dynamic-value predicate class accepting a `Valor::Tabula` with exactly the requested origin tag.
///
/// The caller supplies the nominal tag separately. This code alone identifies no particular genus.
pub const VALOR_CLASS_GENUS: u32 = 10;
/// Origin marker recorded by the host when a tensor is boxed into a `valor` list.
///
/// This lives in the origin-metadata namespace, not the boxed-member tag namespace: its numeric
/// equality with [`TYPE_TAG_NUMERUS`] does not make a tensor an integer. [`VALOR_CLASS_LISTA`]
/// excludes values carrying this marker.
pub const VALOR_ORIGIN_TENSOR: u64 = 1;

// FaberRtTrapKindV1 is the signed selector passed to SYMBOL_TRAP. Unlike STATUS_CODES these
// classify a call that does not return. Shared trap policy owns the exit classes and message
// prefix; the host treats an unknown selector as a program-logic failure.
abi_enum_family! {
    TRAP_KIND_ROWS: type FaberRtTrapKindV1 = i32 {
        // A broken program check (for example index/store): `error: <message>`, exit 70.
        TRAP_KIND_PROGRAM_LOGIC = 0,
        // A value could not be converted: `error: <message>`, exit 65.
        TRAP_KIND_CONVERSION = 1,
        // Explicit abort: `abort: <message>`, normally exit 70. A registered fault-code prefix in
        // the reason selects that fault's exit class instead (see the shared trap contract).
        TRAP_KIND_ABORT = 2,
    }
}

// FaberRtInstansPrecisionV1 selects the requested instant precision; the codes are ordinal
// selectors, not duration multipliers. Conversion/retagging rejects an unknown precision code.
abi_enum_family! {
    INSTANS_PRECISION_ROWS: type FaberRtInstansPrecisionV1 = u32 {
        // Second precision (10^0 subdivisions per second); zero is a valid selector.
        INSTANS_PRECISION_SECONDS = 0,
        // Millisecond precision (10^3 subdivisions per second).
        INSTANS_PRECISION_MILLIS = 1,
        // Microsecond precision (10^6 subdivisions per second).
        INSTANS_PRECISION_MICROS = 2,
        // Nanosecond precision (10^9 subdivisions per second).
        INSTANS_PRECISION_NANOS = 3,
    }
}

// FaberRtArrayRangeModeV1 selects the copied range for SYMBOL_ARRAY_RANGE; the source is unchanged.
// Used bounds/counts clamp to length when nonnegative; negative ones or an unknown mode fail with
// an invalid-argument status. Only SLICE uses the second integer argument.
abi_enum_family! {
    ARRAY_RANGE_MODE_ROWS: type FaberRtArrayRangeModeV1 = u32 {
        // Copy [first, second); reversed bounds produce an empty result at the end bound.
        ARRAY_RANGE_SLICE = 1,
        // Copy the first `first` cells, or the whole array if the count exceeds length.
        ARRAY_RANGE_TAKE = 2,
        // Copy the last `first` cells, or the whole array if the count exceeds length.
        ARRAY_RANGE_TAKE_LAST = 3,
        // Copy the suffix after dropping up to `first` cells from the front.
        ARRAY_RANGE_DROP_FIRST = 4,
    }
}

// FaberRtArrayLiftOpV1 selects an operation for the three SYMBOL_ARRAY_LIFT_* rows. The arithmetic
// and comparison codes are stable; boolean ops are appended and only serve VALUE_KIND_I1 cells.
abi_enum_family! {
    ARRAY_LIFT_OP_ROWS: type FaberRtArrayLiftOpV1 = u32 {
        // Elementwise addition.
        ARRAY_LIFT_ADD = 0,
        // Elementwise subtraction.
        ARRAY_LIFT_SUB = 1,
        // Elementwise multiplication.
        ARRAY_LIFT_MUL = 2,
        // Elementwise floored division.
        ARRAY_LIFT_DIV = 3,
        // Elementwise floored remainder.
        ARRAY_LIFT_MOD = 4,
        // Elementwise maximum.
        ARRAY_LIFT_MAX = 5,
        // Elementwise minimum.
        ARRAY_LIFT_MIN = 6,
        // Elementwise less-than comparison.
        ARRAY_LIFT_LT = 7,
        // Elementwise greater-than comparison.
        ARRAY_LIFT_GT = 8,
        // Elementwise less-than-or-equal comparison.
        ARRAY_LIFT_LTE = 9,
        // Elementwise greater-than-or-equal comparison.
        ARRAY_LIFT_GTE = 10,
        // Elementwise value equality comparison.
        ARRAY_LIFT_VALUE_EQ = 11,
        // Elementwise value inequality comparison.
        ARRAY_LIFT_VALUE_NE = 12,
        // Elementwise true division.
        ARRAY_LIFT_TRUE_DIV = 13,
        // Elementwise numeric negation.
        ARRAY_LIFT_NEG = 14,
        // Boolean conjunction over VALUE_KIND_I1 cells.
        ARRAY_LIFT_AND = 15,
        // Boolean disjunction over VALUE_KIND_I1 cells.
        ARRAY_LIFT_OR = 16,
        // Boolean negation over VALUE_KIND_I1 cells.
        ARRAY_LIFT_NOT = 17,
    }
}

// FaberRtArrayOptionModeV1 selects SYMBOL_ARRAY_OPTION. INDEX uses the supplied zero-based index;
// other shared modes ignore it. Out-of-range indices and empty arrays yield an absent option, while
// an unknown mode or invalid array handle is a status failure. REMOVE modes mutate the source.
abi_enum_family! {
    ARRAY_OPTION_MODE_ROWS: type FaberRtArrayOptionModeV1 = u32 {
        // Read at the supplied index without mutation; a negative index is absent.
        ARRAY_OPTION_INDEX = 1,
        // Read the first element without removing it.
        ARRAY_OPTION_FIRST = 2,
        // Read the last element without removing it.
        ARRAY_OPTION_LAST = 3,
        // Remove and return the first element, shifting the remaining cells.
        ARRAY_OPTION_REMOVE_FIRST = 4,
        // Remove and return the last element.
        ARRAY_OPTION_REMOVE_LAST = 5,
        // Return the optional index of the largest element (first index wins ties).
        ARRAY_OPTION_ARG_MAX = 0x100,
        // Return the optional index of the smallest element (first index wins ties).
        ARRAY_OPTION_ARG_MIN = 0x101,
    }
}

/// Ordered `(status name, signed code)` rows for returned host-call outcomes.
///
/// Zero (`STATUS_OK`) denotes success; nonzero values distinguish failure classes, including the
/// typed failable-result channel. These are not process exit codes or [`FaberRtTrapKindV1`]
/// selectors. A caller must inspect the status before interpreting a result payload; a failable
/// error payload is meaningful on `STATUS_FALLIBLE`, not on ordinary host failures.
///
/// The runtime owns its `FaberRtStatusV1 { code }` carrier layout; this table owns only the codes.
/// There are no individual `STATUS_*` constants in this crate: the names are strings for payload
/// rendering, which can generate such constants. No sentinel row exists, and unknown codes have no
/// meaning assigned here.
pub const STATUS_CODES: &[(&str, i32)] = &[
    // The operation succeeded; any success payload follows its own carrier contract.
    ("STATUS_OK", 0),
    // The caller supplied an invalid or malformed argument.
    ("STATUS_INVALID_ARGUMENT", 1),
    // A host I/O operation failed.
    ("STATUS_IO_ERROR", 2),
    // The host caught a panic rather than unwinding through the ABI.
    ("STATUS_PANIC", 3),
    // The host does not implement this operation or payload representation.
    ("STATUS_UNSUPPORTED", 4),
    // Failable error-channel discriminator. Status-first multi-value `(i32 status, payload…)`:
    // `STATUS_OK` + success payload on the happy path, `STATUS_FALLIBLE` + typed `ReturnError`
    // payload when the failable channel fires (`iace` throw / `⇥` propagation / `fac`/`cape`
    // recovery).
    ("STATUS_FALLIBLE", 5),
    // A well-formed numeric value past the cell's range is its own failure,
    // worded separately from malformed text by the host's status code.
    ("STATUS_OUT_OF_RANGE", 6),
];

abi_diagnostics! {
    ("nota", "ptr", "__faber_rt_v1_diagnostic_nota_ptr"),
    ("nota", "text", "__faber_rt_v1_diagnostic_nota_text"),
    ("nota", "ascii", "__faber_rt_v1_diagnostic_nota_ascii"),
    ("nota", "i64", "__faber_rt_v1_diagnostic_nota_i64"),
    ("nota", "u64", "__faber_rt_v1_diagnostic_nota_u64"),
    ("nota", "i1", "__faber_rt_v1_diagnostic_nota_i1"),
    ("nota", "float", "__faber_rt_v1_diagnostic_nota_f32"),
    ("nota", "double", "__faber_rt_v1_diagnostic_nota_f64"),
    ("nota", "i8", "__faber_rt_v1_diagnostic_nota_i8"),
    ("nota", "i32", "__faber_rt_v1_diagnostic_nota_i32"),
    ("nota", "d64", "__faber_rt_v1_diagnostic_nota_d64"),
    ("mone", "ptr", "__faber_rt_v1_diagnostic_mone_ptr"),
    ("mone", "text", "__faber_rt_v1_diagnostic_mone_text"),
    ("mone", "ascii", "__faber_rt_v1_diagnostic_mone_ascii"),
    ("mone", "i64", "__faber_rt_v1_diagnostic_mone_i64"),
    ("mone", "d64", "__faber_rt_v1_diagnostic_mone_d64"),
    ("scribe", "ptr", "__faber_rt_v1_diagnostic_scribe_ptr"),
    ("scribe", "text", "__faber_rt_v1_diagnostic_scribe_text"),
    ("scribe", "i64", "__faber_rt_v1_diagnostic_scribe_i64"),
    ("scribe", "i32", "__faber_rt_v1_diagnostic_scribe_i32"),
    ("scribe", "double", "__faber_rt_v1_diagnostic_scribe_f64"),
    ("scribe", "d64", "__faber_rt_v1_diagnostic_scribe_d64"),
    ("vide", "ptr", "__faber_rt_v1_diagnostic_vide_ptr"),
    ("vide", "text", "__faber_rt_v1_diagnostic_vide_text"),
    ("vide", "ascii", "__faber_rt_v1_diagnostic_vide_ascii"),
    ("vide", "i64", "__faber_rt_v1_diagnostic_vide_i64"),
    ("vide", "d64", "__faber_rt_v1_diagnostic_vide_d64"),
}

/// Process-wide registration of the CLIF runtime a compiler build links: the JIT import table
/// and the host calls build-time `praefixum` evaluation makes itself.
pub mod clif_host;

#[cfg(test)]
#[path = "lib_test.rs"]
mod lib_test;
