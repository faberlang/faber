//! Trap contract: the one stderr line and the one exit status of every
//! Faber-raised failure. The executable does not know the source locale, so
//! the runtime's own trap text is fixed English in every locale.
//!
//! ## Two kinds of failure
//!
//! 1. **Native failures** (a real target panic, a segfault, an out-of-memory
//!    kill, a Go runtime crash) keep the target's own stderr and exit status,
//!    passed through untouched: Faber cannot know every target's codes.
//! 2. **Faber-raised failures** are checks Faber overlays on the target (an
//!    index out of bounds, a missing key, a failed conversion, an unhandled
//!    failable call, a store that does not fit). They own their whole surface,
//!    identical on every target that adopts this contract: one stderr line and
//!    one sysexits class for what failed.
//!
//! ## The trap line
//!
//! The prefix says who stopped the program. `abort: <text>` is only for
//! `mori` and a failed `adfirma`; every failure the language raises, including
//! the compiler-generated checks lowered as MIR aborts (a range step, a map
//! changed during iteration, a negative exponent) and an unhandled failable
//! call reaching `main`, prints `error: <text>` (see [`Trap::line`] and
//! `trap_line`). The explicit aborts exit with the class their reason selects
//! (see `abort_exit_class`); every other failure takes its class from
//! `TRAP_TABLE`. Output written before the failure is kept.
//!
//! For a built-in family failure whose fault code is registered, the
//! stderr line is `error[ERRnnn]: <text>` ([`trap_line_with_code`],
//! [`Trap::line`]). That form is what `docs/design/built-in-error-codes.md`
//! rules (approved 2026-11-25, which also retired the separate `F####` space
//! this module once named), and every family-named failure has its registry
//! row, so [`Trap::line`] renders the coded form for all of them. The routes
//! that render the plain `error: <text>` form from the failure text keep
//! doing so until they adopt this formatter, and a registered
//! compiler-managed fault carries its code as the first word of its abort
//! reason instead (`abort: ERR001 ...`, see `abort_exit_class`). Whichever
//! form a route renders, the code travels on stderr and never in the exit
//! status: a POSIX exit status is 8 bits, so a code such as 912 would arrive
//! as 144 and collide with real statuses and with the `128+N` signal
//! statuses.
//!
//! ## The exit class
//!
//! The class is a `sysexits.h` value in 64..=77. Faber never emits 126, 127 or
//! `128+N` (those belong to shells and signals), and `process.exit_process(n)`
//! still exits `n` exactly as written.
//!
//! ## The trap text
//!
//! The words of a Faber-raised failure are defined once, in `text`. The
//! runner, the clif lowering and the clif runtime all take their message from
//! there, so the same trap reads the same on every route.
//!
//! KEEP IN SYNC: `runtime/clif/src/lib.rs` takes its class from this table
//! through `exit_trap`; the runner takes it from `RunnerError::exit_status`.
//! The Rust runtime package's `contract::trap` module is a faithful copy of the two line
//! prefixes and the conversion and program-logic classes (the Rust runtime
//! package is standalone and cannot depend on this crate).

use crate::fault_codes::FAULT_CODES;

/// Prefix of the one stderr line of a Faber-raised failure.
pub const TRAP_LINE_PREFIX: &str = "error: ";

/// Prefix of the one stderr line of an explicit program abort.
pub const ABORT_LINE_PREFIX: &str = "abort: ";

/// The stderr line (without the newline) a Faber-raised failure prints:
/// [`TRAP_LINE_PREFIX`] followed by `text`.
#[must_use]
pub fn trap_line(text: &str) -> String {
    format!("{TRAP_LINE_PREFIX}{text}")
}

/// The stderr line (without the newline) of a Faber-raised failure whose
/// registered fault code is known: the [`TRAP_LINE_PREFIX`] word with the
/// bracketed `ERRnnn` code, then `text` — `error[ERR001]: not found`. The
/// code comes from the registry ([`Trap::fault_code`], or a diagnostic's
/// `fault_family`/`fault_variant` record); a failure with no registered code
/// prints the plain [`trap_line`] instead. This is the contract-side
/// formatter for the form `docs/design/built-in-error-codes.md` proposes:
/// no route emits it yet. The code rides stderr only, never the exit status.
#[must_use]
pub fn trap_line_with_code(code: &str, text: &str) -> String {
    let word = TRAP_LINE_PREFIX.trim_end_matches(": ");
    format!("{word}[{code}]: {text}")
}

// Canonical numeric status payload labels, also used by the trap text projection.
const INTEGER_LABEL: &str = "numerus";
const FLOAT_LABEL: &str = "fractus";
const TEXT_LABEL: &str = "textus";
const DECIMAL_LABEL: &str = "decimal";

/// The text of each Faber-raised failure.
///
/// A route never spells one of these inline: the runner, the clif lowering and
/// the clif runtime all call into this module, so the trap line is
/// byte-identical across routes. The strings are the whole visible surface —
/// no route may reword, re-case, or append to one.
pub mod text {
    /// Translate Faber scalar type labels into the English words used in traps.
    /// Known canonical labels project to English; unknown labels are
    /// caller-owned English and pass through unchanged.
    #[must_use]
    pub fn type_word(label: &str) -> &str {
        match label {
            super::INTEGER_LABEL => "integer",
            super::FLOAT_LABEL => "float",
            super::TEXT_LABEL => "text",
            "bivalens" => "bool",
            "instans" => "instant",
            "littera" => "character",
            super::DECIMAL_LABEL => "decimal",
            "valor" => "value",
            "lista" => "list",
            "verba" => "words",
            "paginae" => "pages",
            "ranged lista" => "ranged list",
            "tabula" => "map",
            "genus" => "record",
            "nihil" => "none",
            "sermo" => "channel",
            other => other,
        }
    }

    /// Literal labels passed to conversion message constructors by runtime routes.
    pub const CALLER_LABELS: &[&str] = &[
        "ascii",
        "bits",
        "bits list",
        "bivalens",
        "bounded ascii",
        "decimal",
        "fractus",
        "instans",
        "json",
        "list<b8>",
        "lista",
        "littera",
        "map",
        "matrix",
        "nihil",
        "numerus",
        "paginae",
        "ranged lista",
        "sermo",
        "tabula",
        "tensor",
        "text",
        "textus",
        "valor",
        "vector",
        "verba",
    ];

    /// A value that cannot be converted `from` one type `to` another.
    #[must_use]
    pub fn conversion_failed(from: &str, to: &str) -> String {
        format!("{} to {} conversion failed", type_word(from), type_word(to))
    }

    /// A converted value that does not fit the `to` type.
    #[must_use]
    pub fn conversion_out_of_range(from: &str, to: &str) -> String {
        let from = type_word(from);
        let to = type_word(to);
        match (from, to) {
            ("integer", "integer") => INTEGER_CONVERSION_OUT_OF_RANGE.to_owned(),
            ("float", "integer") => FLOAT_TO_INTEGER_CONVERSION_OUT_OF_RANGE.to_owned(),
            _ if from == to => format!("{to} conversion out of range"),
            _ => format!("{from} to {to} conversion out of range"),
        }
    }

    /// A tensor gather ID has a non-integer carrier.
    #[must_use]
    pub fn tensor_gather_non_integer(value: &str) -> String {
        format!("tensor gather id is not an integer: {value}")
    }

    /// A text value that cannot be parsed as a numeric value.
    pub const TEXTUS_TO_NUMERUS_CONVERSION_FAILED: &str = "text to integer conversion failed";

    /// An integer reply or conversion does not fit the destination integer cell.
    pub const INTEGER_CONVERSION_OUT_OF_RANGE: &str = "integer conversion out of range";

    /// A binary float cannot be represented by the destination integer cell.
    pub const FLOAT_TO_INTEGER_CONVERSION_OUT_OF_RANGE: &str =
        "float to integer conversion out of range";

    /// A parsed text numeric value does not fit the requested numeric cell.
    pub const TEXTUS_TO_NUMERUS_CONVERSION_OUT_OF_RANGE: &str =
        "text to integer conversion out of range";

    /// An instant's epoch count does not fit the destination integer cell.
    pub const INSTANS_TO_NUMERUS_CONVERSION_OUT_OF_RANGE: &str =
        "instant to integer conversion out of range";

    /// A text value cannot be converted to an instant.
    pub const TEXTUS_TO_INSTANS_CONVERSION_FAILED: &str = "text to instant conversion failed";

    /// An optional numeric value cannot be converted to its target.
    pub const OPTIONAL_NUMERIC_CONVERSION_FAILED: &str = "optional numeric conversion failed";

    /// A Valor value cannot be converted to an instant.
    pub const VALOR_TO_INSTANS_CONVERSION_FAILED: &str = "value to instant conversion failed";

    /// A Valor or JSON value cannot provide the required genus fields.
    pub const VALOR_TO_GENUS_CONVERSION_FAILED: &str = "value to record conversion failed";

    /// A value cannot be converted to a single `littera` character or digit.
    pub const LITTERA_CONVERSION_FAILED: &str = "character conversion failed";

    /// A sermo conversation reply ended in an error or a cancellation.
    pub const SERMO_REPLY_CONVERSION_FAILED: &str = "channel reply conversion failed";

    /// A regex literal's pattern does not compile; a runtime detail follows.
    pub const INVALID_REGEX_LITERAL: &str = "invalid regex literal";

    /// A stepped interval has a zero or negative step.
    pub const INTERVAL_STEP: &str = "interval step must be positive";

    /// An unstepped interval's bounds are reversed.
    pub const INTERVAL_BOUNDS_MONOTONIC: &str = "interval bounds must be monotonic (start ≼ end)";

    /// Clamping produced no interval members.
    pub const INTERVAL_CLAMP_EMPTY: &str = "interval clamp produced an empty interval";

    /// A bounded collection push reached its capacity.
    pub const BOUNDED_COLLECTION_PUSH_AT_CAPACITY: &str = "bounded collection push at capacity";

    /// A negative shift count is not a valid integer operation.
    pub const NEGATIVE_SHIFT_COUNT: &str = "negative shift count";

    /// A successful non-null assertion was made on `nihil`.
    pub const UNWRAP_OF_NIHIL: &str = "unwrap of none";

    /// A `mut` union parameter returned holding a different member than the concrete
    /// argument place passed in.
    pub const MUT_UNION_MEMBER_CHANGED: &str =
        "mutable union parameter changed its concrete member";

    /// A failed assertion without a custom message.
    pub const ASSERTION_FAILED: &str = "assertion failed";

    /// A stepped range has a zero or negative step.
    pub const RANGE_STEP: &str = "range step must be positive";

    /// A map's size changed while a loop walked it.
    pub const MAP_CHANGED_DURING_ITERATION: &str = "map changed size during iteration";

    /// An integer power was given a negative exponent.
    pub const NEGATIVE_EXPONENT: &str = "integer power failed: negative exponent";

    /// An exact intermediate or a checked operation left its range.
    pub const NUMERUS_OVERFLOW: &str = "integer overflow";

    /// A zero divisor in integer arithmetic, including division and remainder.
    pub const NUMERUS_DIVISION_FAILED: &str = "integer division failed";

    /// An index or window bound into a collection that is negative. It is its
    /// own failure, not the collection's out-of-bounds one, on every route.
    pub const NEGATIVE_INDEX: &str = "expected non-negative integer index";

    /// A scalar index read of a text that is past the last character.
    pub const TEXT_INDEX_OUT_OF_BOUNDS: &str = "text index out of bounds";

    /// A scalar index read of a list that is past the last item.
    pub const LIST_INDEX_OUT_OF_BOUNDS: &str = "array index out of bounds";

    /// A keyed read of a map (or ledger) whose key is absent.
    pub const MAP_MISSING_KEY: &str = "map missing key";

    /// An index into a byte list (`list<b8>`) that is out of range.
    pub const BYTES_INDEX_TRAP: &str = "list<b8> index trap";

    /// A byte list (`list<b8>`) read as an endian-ordered scalar whose length
    /// is not the scalar's width.
    pub const BYTES_ENDIAN_WIDTH_MISMATCH: &str = "list<b8> endian width mismatch";

    /// An endian-ordered scalar conversion of a byte list at a width the
    /// conversion does not cover.
    pub const BYTES_ENDIAN_WIDTH_UNSUPPORTED: &str = "list<b8> endian width unsupported";

    /// A byte list that is not valid UTF-8 converted to text.
    pub const BYTES_TO_TEXT_FAILED: &str = "list<b8> to text conversion failed";

    /// A byte list that is not ASCII converted to ascii text.
    pub const BYTES_TO_ASCII_FAILED: &str = "list<b8> to ascii conversion failed";

    /// A `list<b8>` converted to `lista` at an element type other than `u8`.
    pub const BYTES_TO_LISTA_REQUIRES_U8: &str = "list<b8> to list conversion requires list<u8>";

    /// A zero divisor in modular-word arithmetic.
    pub const MODULUS_DIVISION_FAILED: &str = "modular division failed";

    /// Conversion of textus to bounded textus exceeded the target capacity.
    pub const TEXTUS_TO_BOUNDED_TEXTUS_FAILED: &str = "text to bounded text conversion failed";

    /// A byte list longer than the capacity of the bounded byte list it is
    /// converted to.
    pub const BYTES_TO_BOUNDED_FAILED: &str = "list<b8> to bounded list<b8> conversion failed";

    /// Prefix for the detailed failure text of an invalid constant regex literal.
    pub const INVALID_REGEX_LITERAL_PREFIX: &str = "invalid regex literal: ";

    /// A general list longer than the capacity of the bounded list it is
    /// converted to.
    pub const LIST_TO_BOUNDED_FAILED: &str = "list to bounded list conversion failed";

    /// A byte list whose length does not fill the vector it is converted to.
    pub const BYTES_VECTOR_LENGTH_MISMATCH: &str = "list<b8> to vector length mismatch";

    /// A vector whose encoded bytes do not fill the requested byte list.
    pub const VECTOR_BYTES_LENGTH_MISMATCH: &str = "vector to list<b8> length mismatch";

    /// A byte list whose length does not fill the tensor it is converted to.
    pub const BYTES_TENSOR_LENGTH_MISMATCH: &str = "list<b8> tensor length mismatch";

    /// A packed-word list whose length is not the shape's padded word count.
    pub const PACKED_WORDS_LENGTH_MISMATCH: &str = "packed tensor word count does not match shape";

    /// A width-changing `lista<bN>` conversion whose byte total is not a whole
    /// number of target elements.
    pub const BITS_LIST_LENGTH_MISMATCH: &str = "bits list length mismatch";

    /// A scalar lifted into a tensor shape was negative.
    pub const TENSOR_SHAPE_SCALAR_NEGATIVE: &str = "tensor shape scalar is negative";

    /// A run-time conversion shape contains a negative extent. Keep the bad value.
    #[must_use]
    pub fn size_lift_negative(value: i64) -> String {
        format!("size lift must be non-negative: {value}")
    }

    /// Normalize the half-open window `start‥end` against `len` items: the
    /// `(usize, usize)` slice bounds when the window lies fully inside
    /// (`0 ≼ start ≼ end ≼ len`, with `end == len` allowed), `None`
    /// otherwise. The bounds arrive as signed values because an inclusive end
    /// has already been advanced by one and may overflow the unsigned domain;
    /// a `None` return is the caller's cue to raise the outside-window words
    /// ([`list_window_outside`] or [`text_window_outside`]).
    #[must_use]
    pub fn window_inside(start: i128, end: i128, len: usize) -> Option<(usize, usize)> {
        if 0 <= start && start <= end && end <= i128::try_from(len).ok()? {
            Some((usize::try_from(start).ok()?, usize::try_from(end).ok()?))
        } else {
            None
        }
    }

    /// A list window that does not fit, named without its runtime bounds.
    /// A fault record carries only the site identity, so its line uses this
    /// detail-free text rather than inventing bounds it does not have.
    pub const LIST_WINDOW_OUT_OF_BOUNDS: &str = "list window out of bounds";

    /// A text window that does not fit, named without its runtime bounds.
    /// Same rule as [`LIST_WINDOW_OUT_OF_BOUNDS`].
    pub const TEXT_WINDOW_OUT_OF_BOUNDS: &str = "text window out of bounds";

    /// A list window `xs[lo‥hi]` that does not lie fully inside the list.
    /// The bounds are the half-open window as signed values (an inclusive end
    /// already advanced by one); `len` is the list length. The message keeps
    /// the `‥` window spelling of the source operation.
    #[must_use]
    pub fn list_window_outside(start: i128, end: i128, len: usize) -> String {
        format!("list range {start}‥{end} outside 0‥{len}")
    }

    /// A text window `s[lo‥hi]` that does not lie fully inside the text, in
    /// characters; same bounds convention as [`list_window_outside`]. Counting
    /// characters, not bytes, matches how text indexing reads the same
    /// operation's in-bounds path.
    #[must_use]
    pub fn text_window_outside(start: i128, end: i128, len: usize) -> String {
        format!("text range {start}‥{end} outside 0‥{len}")
    }

    /// `sqrt` of a negative number.
    pub const SQRT_OF_NEGATIVE_FLOAT: &str = "sqrt of negative float";

    /// `log` of a non-positive number.
    pub const LOG_REQUIRES_POSITIVE_INPUT: &str = "log requires positive input";

    /// `log` produced a non-finite result.
    pub const LOG_NON_FINITE_RESULT: &str = "log produced non-finite result";

    /// `exp` left the finite floating-point range.
    pub const EXP_OVERFLOW: &str = "exp overflow";

    /// An unbounded integer index does not fit the signed index carrier.
    pub const INTEGER_INDEX_OUT_OF_RANGE: &str = "integer index out of range";

    /// An absent optional was read where a value is required.
    pub const OPTION_NONE_REQUIRED: &str = "none where a value is required";

    /// A process exit status outside `0..=255`.
    pub const MAIN_EXIT_OUT_OF_RANGE: &str = "main exit code outside 0..255";

    /// A negative store value in an unsigned slot adds this note after the store message.
    pub const UNSIGNED_SLOT_NEGATIVE: &str =
        " (a negative value cannot be stored in an unsigned slot)";

    /// A recoverable failure reached a function whose alternate-exit type cannot describe it.
    pub const RECOVERABLE_FAILURE_CHANNEL: &str =
        "recoverable runtime failure requires text-compatible alternate-exit type";

    /// A `sermo` value could not be materialized into its result cell.
    pub const SERMO_MATERIALIZATION_FAILED: &str = "channel materialization failed";

    /// An ascii pack width is too large for the packed cell.
    pub const ASCII_PACK_WIDTH_OVERFLOW: &str = "ascii packing exceeds the available width";

    /// An ascii pack source is negative; the digits of a negative value are not packed.
    pub const ASCII_PACK_NEGATIVE_SOURCE: &str = "ascii packing cannot use a negative source";

    /// A value kind `format_value` cannot render was passed to a format specification.
    pub const FORMAT_VALUE_OPERAND: &str = "value cannot be formatted with ¶";

    /// A decimal value cannot be stored in the 64-bit `d64` carrier.
    pub const D64_DOES_NOT_FIT: &str = " does not fit in `d64`";

    /// A decimal store trap names the site that produced the value.
    #[must_use]
    pub fn d64_store_suffix(site: &str) -> String {
        format!("{D64_DOES_NOT_FIT} ({site})")
    }

    /// A finished tensor cell does not fit the tensor's declared element width.
    /// The store, not the arithmetic, is where a width applies: the finished
    /// value is exact, and only its landing in the cell is refused.
    #[must_use]
    pub fn tensor_element_does_not_fit(value: i128, element: &str) -> String {
        format!("{value} does not fit in `{element}` (tensor element)")
    }

    /// An interval expansion would be longer than the materializer can hold.
    pub const INTERVAL_MATERIALIZATION_OVERFLOW: &str = "interval materialization length overflow";

    /// A value has no open-data (boxed `valor`) form on the clif target.
    pub const OPEN_DATA_UNAVAILABLE: &str = "this value has no open-data form on the clif target";

    /// A value kind has no representation in the kernel valor bridge.
    pub const VALUE_OUTSIDE_KERNEL_VALOR_BRIDGE: &str =
        "value variant is outside kernel value bridge";

    /// A map key reached the kernel valor bridge as something other than textus.
    pub const MAP_KEY_NOT_TEXTUS_VALOR: &str = "map key is not text value";

    /// Native call frames exceeded the runner's depth limit.
    pub const CALL_DEPTH_LIMIT_EXCEEDED: &str = "call depth limit of 10000 exceeded";

    /// The arena could not obtain memory for a runtime allocation.
    pub const OUT_OF_MEMORY: &str = "out of memory";

    /// A `replace-each` result and its replacement count disagree.
    pub const REPLACE_EACH_COUNT_MISMATCH: &str = "replace-each count mismatch";

    /// A keyed sort received parallel lists of different lengths.
    pub const SORT_BY_KEYS_LENGTH_MISMATCH: &str = "sort by keys length mismatch";

    /// An `argmax`/`argmin` receiver holds an element kind the operation cannot order.
    pub const ARGMAX_TYPE_MISMATCH: &str = "argmax/argmin receiver type mismatch";

    /// A constant unbounded integer could not be parsed.
    pub const INF_MALFORMED_INTEGER_CONSTANT: &str = "malformed integer constant";

    /// An unbounded integer operation has no clif implementation.
    pub const INF_UNSUPPORTED_OPERATION: &str = "unsupported inf operation";

    /// An unbounded integer sum received a non-integer element.
    pub const INF_SUM_ELEMENT_TYPE_MISMATCH: &str = "inf sum element type mismatch";

    /// A shift would grow an unbounded integer past the runner ceiling.
    pub const INF_SIZE_EXHAUSTED_IN_SHIFT: &str = "inf size exhausted in shift";

    /// An unbounded integer shift received an operation it does not define.
    pub const INF_INVALID_SHIFT_OPERATION: &str = "invalid inf shift operation";

    /// A read of standard input failed.
    #[must_use]
    pub fn stdin_read_failed(error: impl std::fmt::Display) -> String {
        format!("stdin read failed: {error}")
    }

    /// Parsing an unbounded integer text token grew past the digit ceiling.
    #[must_use]
    pub fn inf_digit_ceiling_exceeded(digits: usize) -> String {
        format!(
            "inf size exhausted in text to inf: the digit token exceeds the runner ceiling of \
             {digits} digits"
        )
    }

    /// An unbounded integer operation would grow past the runner ceiling, named by `operation`.
    #[must_use]
    pub fn inf_size_exhausted(operation: &str, bits: u64) -> String {
        format!(
            "inf size exhausted in {operation}: the value would exceed the runner ceiling of \
             {bits} bits"
        )
    }

    /// A `sermo` route was opened with no host provider registered.
    #[must_use]
    pub fn sermo_route_before_provider(route: &str) -> String {
        format!("channel route {route} before runner provider runtime")
    }

    /// A send tried to append an item after its outbound view was finished.
    pub const SERMO_SEND_HALF_CLOSED: &str = "send half-stream is closed";

    /// A flush of a conversation's outbound view after that view's finish closed it.
    /// The same words the MIR runner's flush failure carries, so both routes read alike.
    pub const SERMO_FLUSH_AFTER_CLOSED_SEND_HALF: &str = "channel flush after closed send half";

    /// Two list operands of a list lift have different lengths.
    #[must_use]
    pub fn list_lift_length_mismatch(operation: &str) -> String {
        format!("list {operation} length mismatch")
    }

    /// A tensor value reached a runtime operation with the wrong element kind.
    pub const TENSOR_NUMERIC_ELEMENT_TYPE_MISMATCH: &str = "tensor numeric element type mismatch";

    /// A tensor sum received an element kind it cannot add.
    pub const TENSOR_SUM_ELEMENT_TYPE_MISMATCH: &str = "tensor sum element type mismatch";

    /// A tensor sum received a non-numeric element kind.
    pub const TENSOR_SUM_REQUIRES_NUMERIC_ELEMENTS: &str = "tensor sum requires numeric elements";

    /// A tensor extremum received an element kind it cannot order.
    pub const TENSOR_EXTREMUM_ELEMENT_TYPE: &str = "tensor extremum element type";

    /// A tensor shape list holds an element that is not a numerus.
    pub const TENSOR_SHAPE_ELEMENT_NOT_NUMERUS: &str = "tensor shape element is not integer";

    /// A tensor conversion produced the wrong number of elements.
    pub const TENSOR_CONVERSION_COUNT: &str = "tensor conversion count";

    /// Tensor construction received a different number of elements than its shape.
    pub const TENSOR_CONSTRUCTION_COUNT_MISMATCH: &str =
        "tensor construction element count does not match shape";

    /// A byte-list tensor conversion received a non-byte element.
    pub const BYTES_ELEMENT_NOT_A_BYTE: &str = "list<b8> element is not a byte";

    /// A tensor lift received an unsupported element kind.
    pub const TENSOR_LIFT_ELEMENT_TYPE: &str = "tensor lift element type";

    /// A tensor lift produced the wrong result kind.
    pub const TENSOR_LIFT_RESULT_KIND: &str = "tensor lift result kind";

    /// A tensor lift received an unsupported operator.
    pub const TENSOR_LIFT_OPERATOR: &str = "tensor lift operator";

    /// A tensor lift received an inconsistent shape.
    pub const TENSOR_LIFT_SHAPE: &str = "tensor lift shape";

    /// A tensor lift received the wrong operand count.
    pub const TENSOR_LIFT_OPERANDS: &str = "tensor lift operands";

    /// A tensor matmul received an unsupported element kind.
    pub const TENSOR_MATMUL_ELEMENT_TYPE: &str = "tensor matmul element type";

    /// A tensor store received an unsupported element kind.
    pub const TENSOR_STORE_ELEMENT_KIND: &str = "tensor store element kind";

    /// A tensor store received a value outside its element range.
    pub const TENSOR_STORE_ELEMENT_RANGE: &str = "tensor store element range";

    /// A tensor copy received a mismatched lane count.
    pub const TENSOR_COPY_INTO_LANE_COUNT: &str = "tensor copy into lane count";

    /// A tensor copy received an unsupported element kind.
    pub const TENSOR_COPY_INTO_ELEMENT_KIND: &str = "tensor copy into element kind";

    /// A tensor axis is outside the tensor's rank.
    pub const TENSOR_AXIS_OUT_OF_RANGE: &str = "tensor axis out of range";

    /// A tensor shape expression received a non-integer scalar argument.
    pub const TENSOR_SHAPE_SCALAR_NOT_INTEGER: &str =
        "tensor shape scalar argument is not an integer";

    /// A tensor shape expression's scalar argument is outside the extent carrier.
    pub const TENSOR_SHAPE_EXPRESSION_OUT_OF_RANGE: &str =
        "tensor shape expression argument is out of range";

    /// A tensor shape axis argument is neither a tensor nor a vector.
    pub const TENSOR_SHAPE_AXIS_NOT_TENSOR: &str =
        "tensor shape axis argument is not a tensor or vector";

    /// A tensor shape axis is outside the argument's rank.
    pub const TENSOR_SHAPE_AXIS_OUT_OF_RANGE: &str = "tensor shape axis is out of range";

    /// A tensor shape extent is negative.
    pub const TENSOR_SHAPE_EXTENT_NEGATIVE: &str = "tensor shape extent is negative";

    /// A tensor shape product left the extent carrier.
    pub const TENSOR_SHAPE_PRODUCT_OVERFLOW: &str = "tensor shape product overflow";

    /// A tensor shape affine expression overflowed the extent carrier.
    pub const TENSOR_SHAPE_AFFINE_OVERFLOW: &str = "tensor shape affine expression overflow";

    /// A tensor shape affine expression produced a negative extent.
    pub const TENSOR_SHAPE_AFFINE_NEGATIVE: &str = "tensor shape affine expression is negative";

    /// A tensor shape expression divided by zero.
    pub const TENSOR_SHAPE_DIVISOR_ZERO: &str = "tensor shape expression divisor is zero";

    /// A tensor shape expression's division did not divide exactly.
    pub const TENSOR_SHAPE_DIVISION_INEXACT: &str =
        "tensor shape expression division must be exact";

    /// A tensor conversion expected a different element count.
    #[must_use]
    pub fn tensor_conversion_element_count(expected: usize, actual: usize) -> String {
        format!("tensor conversion expected {expected} elements, got {actual}")
    }

    /// Two tensor runtime shapes disagree.
    #[must_use]
    pub fn tensor_runtime_shape_mismatch(left: u64, right: u64) -> String {
        format!("tensor runtime shape mismatch: {left} != {right}")
    }

    /// A list element was not the scalar kind its accessor requires.
    pub const LIST_ELEMENT_NOT_F64: &str = "list element is not f64";

    /// A list element was not the scalar kind its accessor requires.
    pub const LIST_ELEMENT_NOT_I64: &str = "list element is not i64";

    /// A list element was not the scalar kind its accessor requires.
    pub const LIST_ELEMENT_NOT_BOOL: &str = "list element is not bool";

    /// The clif host runtime's own consistency checks. A correct lowering never
    /// reaches one; if one fires, it prints the same trap line as every other
    /// Faber-raised failure, so its wording lives here too.
    pub mod clif {
        /// A runtime tensor handle was not in the live registry.
        pub const TENSOR_HANDLE: &str = "clif tensor handle";

        /// A tensor cell carried an element kind the operation does not admit.
        pub const TENSOR_ELEMENT_KIND: &str = "clif tensor element kind";

        /// A lane tensor had fewer lanes than the operation reads.
        pub const TENSOR_LANES_UNDERFLOW: &str = "clif tensor lanes underflow";

        /// A tensor shape descriptor was malformed.
        pub const TENSOR_SHAPE_DESCRIPTOR: &str = "clif tensor shape descriptor";

        /// The tensor collector frame stack was empty or inconsistent.
        pub const TENSOR_FRAME_STACK: &str = "clif tensor frame stack";

        /// A tensor creation carried an invalid lane count.
        pub const TENSOR_CREATE_LANE_COUNT: &str = "tensor create lane count";
    }
}

/// A Faber-raised language failure whose stderr line this module fixes.
///
/// The variant is the failure kind; [`Trap::prefix`] follows the operator
/// ruling (only `mori` and a failed `adfirma` abort), and [`Trap::text`] is
/// the one stable wording every target uses. A variant that carries data
/// (a window's bounds, an authored abort reason, a failure value) keeps its
/// stable part here and never lets a route reword the line. `TrapKind` is a
/// different axis: the sysexits class the process exits with.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Trap {
    /// Integer floor division or remainder by zero.
    NumerusDivisionByZero,
    /// An exact intermediate or a checked operation left its range.
    NumerusOverflow,
    /// A modular-word division by zero.
    ModulusDivisionByZero,
    /// A shift count below zero.
    NegativeShiftCount,
    /// A positive shift count that leaves the exact integer range. The
    /// language reports that check with the overflow text, not a separate
    /// shift-count wording.
    ShiftCountTooLarge,
    /// An integer power with a negative exponent.
    NegativeExponent,
    /// A negative index or window bound.
    NegativeIndex,
    /// A scalar list index past the last item.
    ListIndexOutOfBounds,
    /// A list window that does not lie fully inside the list.
    ListWindowOutOfBounds { start: i128, end: i128, len: usize },
    /// A scalar text index past the last character.
    TextIndexOutOfBounds,
    /// A text window that does not lie fully inside the text.
    TextWindowOutOfBounds { start: i128, end: i128, len: usize },
    /// A byte-list index that is out of range.
    BytesIndexOutOfBounds,
    /// A checked tensor store whose coordinates do not address a cell.
    TensorStoreOutOfBounds,
    /// A keyed read of an absent map (or ledger) key.
    MapMissingKey,
    /// A map's size changed while a loop walked it.
    MapChangedDuringIteration,
    /// A push into a bounded collection that is already at capacity.
    BoundedCollectionPushAtCapacity,
    /// A stepped range with a zero or negative step.
    RangeStep,
    /// A stepped interval with a zero or negative step.
    IntervalStep,
    /// An unstepped interval whose bounds are reversed.
    IntervalBoundsMonotonic,
    /// Clamping produced no interval members.
    IntervalClampEmpty,
    /// A non-null assertion was made on `nihil`.
    UnwrapOfNihil,
    /// A failed `adfirma`; `None` uses the default assertion text.
    FailedAssertion(Option<String>),
    /// A conversion that failed or whose value does not fit.
    Conversion(ConversionTrap),
    /// An unhandled failable call reaching `main`; the text is its failure value.
    UnhandledFailable(String),
    /// An explicit `mori` with its authored reason.
    Mori(String),
}

/// The `ArithmeticaFault` identities, in registry order.
const ARITHMETIC_FAULTS: &[Trap] = &[
    Trap::NumerusDivisionByZero,
    Trap::NumerusOverflow,
    Trap::ModulusDivisionByZero,
    Trap::NegativeShiftCount,
    Trap::ShiftCountTooLarge,
    Trap::NegativeExponent,
];

/// The `ArithmeticaFault` failure whose contract sentence is exactly `text`.
///
/// A raise site that hands the runtime one of the shared arithmetic sentences
/// ([`text::NUMERUS_OVERFLOW`] and its siblings) delivers that fault, so the
/// runtime recovers the identity from the sentence itself instead of treating
/// the line as prose. The lookup is an exact match against the contract's own
/// constants, never a classification of free text; a sentence two variants
/// share (`ShiftCountTooLarge` reports through the overflow text) resolves to
/// the first of them, so a site that means the other names its [`Trap`]
/// directly. `None` for every other sentence.
#[must_use]
pub fn arithmetic_fault_for_text(text: &str) -> Option<Trap> {
    ARITHMETIC_FAULTS
        .iter()
        .find(|trap| trap.text() == text)
        .cloned()
}

/// The two conversion failure texts: the conversion did not parse, or the
/// parsed value does not fit the destination type.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ConversionTrap {
    /// The source value cannot be converted.
    Failed { from: String, to: String },
    /// The converted value does not fit the destination type.
    OutOfRange { from: String, to: String },
}

impl ConversionTrap {
    /// Non-default numeric status cases emitted by code generators. Status zero
    /// takes the success edge before a conversion fault is requested.
    pub const SPECIAL_STATUSES: std::ops::RangeInclusive<i32> = 2..=7;

    /// Decode a nonzero numeric conversion status. Status one and unknown
    /// failures retain the runtime's generic text-to-integer identity.
    #[must_use]
    pub fn from_status(status: i32) -> Self {
        match status {
            2 => Self::out_of_range(TEXT_LABEL, INTEGER_LABEL),
            3 => Self::failed(TEXT_LABEL, FLOAT_LABEL),
            4 => Self::out_of_range(DECIMAL_LABEL, INTEGER_LABEL),
            5 => Self::failed(DECIMAL_LABEL, INTEGER_LABEL),
            6 => Self::out_of_range(INTEGER_LABEL, INTEGER_LABEL),
            7 => Self::out_of_range(FLOAT_LABEL, INTEGER_LABEL),
            _ => Self::failed(TEXT_LABEL, INTEGER_LABEL),
        }
    }

    /// A conversion that failed from `from` to `to`.
    #[must_use]
    pub fn failed(from: impl Into<String>, to: impl Into<String>) -> Self {
        Self::Failed {
            from: from.into(),
            to: to.into(),
        }
    }

    /// A conversion from `from` to `to` whose value is out of range.
    #[must_use]
    pub fn out_of_range(from: impl Into<String>, to: impl Into<String>) -> Self {
        Self::OutOfRange {
            from: from.into(),
            to: to.into(),
        }
    }

    /// Reconstruct a conversion trap from a declared fault identity and site types.
    /// Unknown families and variants are not conversion faults.
    #[must_use]
    pub fn from_fault_identity(family: &str, variant: &str, from: &str, to: &str) -> Option<Self> {
        match (family, variant) {
            ("ConversioFault", "Failed") => Some(Self::failed(from, to)),
            ("ConversioFault", "OutOfRange") => Some(Self::out_of_range(from, to)),
            _ => None,
        }
    }

    /// The stable text of the failed conversion.
    #[must_use]
    pub fn text(&self) -> String {
        match self {
            Self::Failed { from, to } => text::conversion_failed(from, to),
            Self::OutOfRange { from, to } => text::conversion_out_of_range(from, to),
        }
    }

    /// Format the caught fault using its registered code and conversion text.
    /// Returns `None` if the identity is absent from the fault-code registry.
    #[must_use]
    pub fn fault_display(&self) -> Option<String> {
        let (family, variant) = self.fault_identity();
        let code = crate::fault_codes::fault_code(family, variant)?;
        Some(format!("[{code}] {}", self.text()))
    }

    /// The declared fault identity: the `ConversioFault` variant the
    /// failure delivers, with `from`/`to` as its declared payload fields.
    #[must_use]
    pub fn fault_identity(&self) -> (&'static str, &'static str) {
        match self {
            Self::Failed { .. } => ("ConversioFault", "Failed"),
            Self::OutOfRange { .. } => ("ConversioFault", "OutOfRange"),
        }
    }
}

impl Trap {
    /// The line prefix: `abort: ` only for `mori` and a failed `adfirma`,
    /// `error: ` for every other language failure.
    #[must_use]
    pub fn prefix(&self) -> &'static str {
        match self {
            Self::Mori(_) | Self::FailedAssertion(_) => ABORT_LINE_PREFIX,
            _ => TRAP_LINE_PREFIX,
        }
    }

    /// The failure text after the prefix.
    #[must_use]
    pub fn text(&self) -> String {
        match self {
            Self::NumerusDivisionByZero => text::NUMERUS_DIVISION_FAILED.to_owned(),
            Self::NumerusOverflow | Self::ShiftCountTooLarge => text::NUMERUS_OVERFLOW.to_owned(),
            Self::ModulusDivisionByZero => text::MODULUS_DIVISION_FAILED.to_owned(),
            Self::NegativeShiftCount => text::NEGATIVE_SHIFT_COUNT.to_owned(),
            Self::NegativeExponent => text::NEGATIVE_EXPONENT.to_owned(),
            Self::NegativeIndex => text::NEGATIVE_INDEX.to_owned(),
            Self::ListIndexOutOfBounds => text::LIST_INDEX_OUT_OF_BOUNDS.to_owned(),
            Self::ListWindowOutOfBounds { start, end, len } => {
                text::list_window_outside(*start, *end, *len)
            }
            Self::TextIndexOutOfBounds => text::TEXT_INDEX_OUT_OF_BOUNDS.to_owned(),
            Self::TextWindowOutOfBounds { start, end, len } => {
                text::text_window_outside(*start, *end, *len)
            }
            Self::BytesIndexOutOfBounds => text::BYTES_INDEX_TRAP.to_owned(),
            Self::TensorStoreOutOfBounds => crate::tensor::ERR_PONDE_INVALID_INDEX.to_owned(),
            Self::MapMissingKey => text::MAP_MISSING_KEY.to_owned(),
            Self::MapChangedDuringIteration => text::MAP_CHANGED_DURING_ITERATION.to_owned(),
            Self::BoundedCollectionPushAtCapacity => {
                text::BOUNDED_COLLECTION_PUSH_AT_CAPACITY.to_owned()
            }
            Self::RangeStep => text::RANGE_STEP.to_owned(),
            Self::IntervalStep => text::INTERVAL_STEP.to_owned(),
            Self::IntervalBoundsMonotonic => text::INTERVAL_BOUNDS_MONOTONIC.to_owned(),
            Self::IntervalClampEmpty => text::INTERVAL_CLAMP_EMPTY.to_owned(),
            Self::UnwrapOfNihil => text::UNWRAP_OF_NIHIL.to_owned(),
            Self::FailedAssertion(message) => message
                .clone()
                .unwrap_or_else(|| text::ASSERTION_FAILED.to_owned()),
            Self::Conversion(conversion) => conversion.text(),
            Self::UnhandledFailable(error) => error.clone(),
            Self::Mori(reason) => reason.clone(),
        }
    }

    /// The complete stderr line (without the newline) of the failure: the
    /// contract-side formatter for the line a route prints, not yet consumed
    /// by any route — the runner and the emitters render [`trap_line`] from
    /// the failure text. A failure whose fault code is registered carries
    /// the code on the line (`error[ERRnnn]: <text>`,
    /// [`trap_line_with_code`]); every family-named failure has its row, so
    /// the coded form is the rule for the `error` failures, and it never
    /// applies to the fatal aborts (`mori`, a failed `adfirma`): they keep
    /// their [`ABORT_LINE_PREFIX`] line.
    #[must_use]
    pub fn line(&self) -> String {
        match self.fault_code() {
            Some(code) => trap_line_with_code(code, &self.text()),
            None => format!("{}{}", self.prefix(), self.text()),
        }
    }

    /// Reconstruct a failure from a declared fault family, variant, and the
    /// conversion site's type names. The five built-in families are the
    /// ruled set; `IoFault` and any unknown name are not built-in failures.
    ///
    /// The window variants are absent: a record carries no runtime bounds,
    /// so its route renders the detail-free
    /// [`text::LIST_WINDOW_OUT_OF_BOUNDS`] or
    /// [`text::TEXT_WINDOW_OUT_OF_BOUNDS`] constant with the variant's code
    /// instead of a trap that would fabricate them.
    #[must_use]
    pub fn from_fault_parts(family: &str, variant: &str, from: &str, to: &str) -> Option<Self> {
        match (family, variant) {
            ("ConversioFault", _) => {
                ConversionTrap::from_fault_identity(family, variant, from, to).map(Self::Conversion)
            }
            ("IndexFault", "NegativeIndex") => Some(Self::NegativeIndex),
            ("IndexFault", "ListIndexOutOfBounds") => Some(Self::ListIndexOutOfBounds),
            ("IndexFault", "TextIndexOutOfBounds") => Some(Self::TextIndexOutOfBounds),
            ("IndexFault", "BytesIndexOutOfBounds") => Some(Self::BytesIndexOutOfBounds),
            ("IndexFault", "TensorStoreOutOfBounds") => Some(Self::TensorStoreOutOfBounds),
            ("MapFault", "MissingKey") => Some(Self::MapMissingKey),
            ("MapFault", "ChangedDuringIteration") => Some(Self::MapChangedDuringIteration),
            ("MapFault", "PushAtCapacity") => Some(Self::BoundedCollectionPushAtCapacity),
            ("RangeFault", "RangeStep") => Some(Self::RangeStep),
            ("RangeFault", "IntervalStep") => Some(Self::IntervalStep),
            ("RangeFault", "IntervalBoundsMonotonic") => Some(Self::IntervalBoundsMonotonic),
            ("RangeFault", "IntervalClampEmpty") => Some(Self::IntervalClampEmpty),
            ("ArithmeticaFault", "DivideByZero") => Some(Self::NumerusDivisionByZero),
            ("ArithmeticaFault", "Overflow") => Some(Self::NumerusOverflow),
            ("ArithmeticaFault", "ModulusDivideByZero") => Some(Self::ModulusDivisionByZero),
            ("ArithmeticaFault", "NegativeShiftCount") => Some(Self::NegativeShiftCount),
            ("ArithmeticaFault", "ShiftCountTooLarge") => Some(Self::ShiftCountTooLarge),
            ("ArithmeticaFault", "NegativeExponent") => Some(Self::NegativeExponent),
            _ => None,
        }
    }

    /// The bare sentence a caught built-in fault carrier renders through
    /// `.nuntius`: the trap text for the carrier's declared identity, with no
    /// code prefix and no runtime detail. A window carrier has no bounds, so
    /// it uses the detail-free [`text::LIST_WINDOW_OUT_OF_BOUNDS`] or
    /// [`text::TEXT_WINDOW_OUT_OF_BOUNDS`] sentence. `None` for an identity
    /// no built-in family names.
    #[must_use]
    pub fn carrier_text(family: &str, variant: &str, from: &str, to: &str) -> Option<String> {
        match (family, variant) {
            ("IndexFault", "ListWindowOutOfBounds") => {
                Some(text::LIST_WINDOW_OUT_OF_BOUNDS.to_owned())
            }
            ("IndexFault", "TextWindowOutOfBounds") => {
                Some(text::TEXT_WINDOW_OUT_OF_BOUNDS.to_owned())
            }
            _ => Self::from_fault_parts(family, variant, from, to).map(|failure| failure.text()),
        }
    }

    /// The fault identity of the failure: the `(family, variant)` pair as
    /// declared in `runtime/faults.fab` (the family unions of
    /// `docs/design/built-in-error-codes.md`). `None` for the failures no
    /// family names: the fatal `mori`, a failed `adfirma`, an unhandled
    /// failable call, and `UnwrapOfNihil`.
    #[must_use]
    pub fn fault_identity(&self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Conversion(conversion) => Some(conversion.fault_identity()),
            Self::NumerusDivisionByZero => Some(("ArithmeticaFault", "DivideByZero")),
            Self::NumerusOverflow => Some(("ArithmeticaFault", "Overflow")),
            Self::ShiftCountTooLarge => Some(("ArithmeticaFault", "ShiftCountTooLarge")),
            Self::ModulusDivisionByZero => Some(("ArithmeticaFault", "ModulusDivideByZero")),
            Self::NegativeShiftCount => Some(("ArithmeticaFault", "NegativeShiftCount")),
            Self::NegativeExponent => Some(("ArithmeticaFault", "NegativeExponent")),
            Self::NegativeIndex => Some(("IndexFault", "NegativeIndex")),
            Self::ListIndexOutOfBounds => Some(("IndexFault", "ListIndexOutOfBounds")),
            Self::ListWindowOutOfBounds { .. } => Some(("IndexFault", "ListWindowOutOfBounds")),
            Self::TextIndexOutOfBounds => Some(("IndexFault", "TextIndexOutOfBounds")),
            Self::TextWindowOutOfBounds { .. } => Some(("IndexFault", "TextWindowOutOfBounds")),
            Self::BytesIndexOutOfBounds => Some(("IndexFault", "BytesIndexOutOfBounds")),
            Self::TensorStoreOutOfBounds => Some(("IndexFault", "TensorStoreOutOfBounds")),
            Self::MapMissingKey => Some(("MapFault", "MissingKey")),
            Self::MapChangedDuringIteration => Some(("MapFault", "ChangedDuringIteration")),
            Self::BoundedCollectionPushAtCapacity => Some(("MapFault", "PushAtCapacity")),
            Self::RangeStep => Some(("RangeFault", "RangeStep")),
            Self::IntervalStep => Some(("RangeFault", "IntervalStep")),
            Self::IntervalBoundsMonotonic => Some(("RangeFault", "IntervalBoundsMonotonic")),
            Self::IntervalClampEmpty => Some(("RangeFault", "IntervalClampEmpty")),
            Self::UnwrapOfNihil
            | Self::FailedAssertion(_)
            | Self::UnhandledFailable(_)
            | Self::Mori(_) => None,
        }
    }

    /// The stable `ERRnnn` code of the failure, looked up in the registry
    /// ([`fault_identity`]). `None` for the failures no family names (the
    /// fatal `mori`, a failed `adfirma`, an unhandled failable call, and
    /// `UnwrapOfNihil`): every family-named failure has its registry row.
    #[must_use]
    pub fn fault_code(&self) -> Option<&'static str> {
        let (family, variant) = self.fault_identity()?;
        crate::fault_codes::fault_code(family, variant)
    }
}

/// What failed, at the grain that decides the exit class.
///
/// The kind exists only to pick a row of [`TRAP_TABLE`]; it is not a
/// diagnostic identity and never reaches the user as a word. Classification
/// is by cause, never by message text (see [`io_fault_kind`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrapKind {
    /// A program's command-line operand failed validation.
    CliOperand,
    /// A value could not be converted from text, json or valor, or a parse
    /// failed.
    Conversion,
    /// A file or directory was not found.
    NotFound,
    /// A service the program needs is unavailable: a device runtime is
    /// missing, a connection was refused.
    Unavailable,
    /// The program broke its own contract: an index out of bounds, a missing
    /// key, a `nonnull` on none, a store that does not fit, a full bounded
    /// collection, a lockstep length mismatch, a bad range step, an unhandled
    /// failable call. Also the class of a failure that fits no other row:
    /// the fallback keeps an unclassified failure from inheriting a more
    /// specific class by accident.
    ProgramLogic,
    /// The operating system refused to run or spawn something.
    OsSpawn,
    /// A file, socket or other resource could not be created.
    CannotCreate,
    /// Any other I/O failure.
    OtherIo,
    /// An operation timed out or failed in a way worth retrying.
    Timeout,
    /// A peer broke a wire protocol.
    Protocol,
    /// The operation was not permitted.
    Permission,
}

/// One row of [`TRAP_TABLE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrapRow {
    /// The failure kind.
    pub kind: TrapKind,
    /// The `sysexits.h` exit class.
    pub class: u8,
    /// The `sysexits.h` name of the class.
    pub name: &'static str,
}

/// Every Faber-raised failure kind and its sysexits class, defined once.
///
/// One row per [`TrapKind`] variant, in declaration order; the unit test pins
/// exhaustiveness, so adding a variant without a row fails the build rather
/// than silently falling back.
// One row per kind; without this rustfmt expands each entry to five lines.
#[rustfmt::skip]
pub const TRAP_TABLE: &[TrapRow] = &[
    TrapRow { kind: TrapKind::CliOperand, class: 64, name: "EX_USAGE" },
    TrapRow { kind: TrapKind::Conversion, class: 65, name: "EX_DATAERR" },
    TrapRow { kind: TrapKind::NotFound, class: 66, name: "EX_NOINPUT" },
    TrapRow { kind: TrapKind::Unavailable, class: 69, name: "EX_UNAVAILABLE" },
    TrapRow { kind: TrapKind::ProgramLogic, class: 70, name: "EX_SOFTWARE" },
    TrapRow { kind: TrapKind::OsSpawn, class: 71, name: "EX_OSERR" },
    TrapRow { kind: TrapKind::CannotCreate, class: 73, name: "EX_CANTCREAT" },
    TrapRow { kind: TrapKind::OtherIo, class: 74, name: "EX_IOERR" },
    TrapRow { kind: TrapKind::Timeout, class: 75, name: "EX_TEMPFAIL" },
    TrapRow { kind: TrapKind::Protocol, class: 76, name: "EX_PROTOCOL" },
    TrapRow { kind: TrapKind::Permission, class: 77, name: "EX_NOPERM" },
];

/// The exit class of the failure kind, taken from [`TRAP_TABLE`] (the unit
/// test pins that the table lists every kind, so the `EX_SOFTWARE` fallback
/// is unreachable in practice; it exists so a missing row still exits as a
/// program-logic failure rather than panicking).
#[must_use]
pub fn exit_class(kind: TrapKind) -> u8 {
    TRAP_TABLE
        .iter()
        .find(|row| row.kind == kind)
        .map_or(70, |row| row.class)
}

/// The exit class of a failure kind as a process exit status: the same value
/// widened to `i32`, ready for `std::process::exit`.
#[must_use]
pub fn exit_status(kind: TrapKind) -> i32 {
    i32::from(exit_class(kind))
}

/// The failure kind of an `IoFault` variant, `None` for a name that is not
/// one. The classification is by the variant, never by the message text.
///
/// Two groupings are worth reading off the table: the environmental
/// refusals (not found, permission, unavailable, timeout) keep their own
/// classes, while everything the program itself asked for wrongly —
/// `InvalidArgument`, `Unset` — lands in [`TrapKind::ProgramLogic`] with the
/// program's own contract breaks.
#[must_use]
pub fn io_fault_kind(variant: &str) -> Option<TrapKind> {
    Some(match variant {
        "NotFound" => TrapKind::NotFound,
        "Permission" => TrapKind::Permission,
        "NotADirectory" | "IsADirectory" | "ConnectionReset" | "Io" | "Closed" => TrapKind::OtherIo,
        "AlreadyExists" | "AddrInUse" => TrapKind::CannotCreate,
        "TimedOut" | "Cancelled" => TrapKind::Timeout,
        "ConnectionRefused" | "Unavailable" => TrapKind::Unavailable,
        "InvalidArgument" | "Unset" => TrapKind::ProgramLogic,
        _ => return None,
    })
}

/// The failure kind of a registered fault code (`ERRnnn`), `None` for a code
/// that is not registered or not an `IoFault` variant. Codes of other
/// families have no row here yet; their aborts fall back to
/// [`TrapKind::ProgramLogic`] through [`abort_exit_class`].
#[must_use]
pub fn fault_code_kind(code: &str) -> Option<TrapKind> {
    FAULT_CODES
        .iter()
        .find(|entry| entry.code == code && entry.family == "IoFault")
        .and_then(|entry| io_fault_kind(entry.variant))
}

/// The exit class of an explicit program abort from its reason text.
///
/// An abort whose reason opens with a registered fault code (`ERR001 ...`, the
/// shape of an unhandled compiler-managed fault) takes that fault's class; any
/// other reason is the program's own abort and takes [`TrapKind::ProgramLogic`].
/// Only the first whitespace-delimited word is examined, so a reason that
/// merely mentions a code later in its text does not match.
#[must_use]
pub fn abort_exit_class(reason: &str) -> u8 {
    let kind = reason
        .split_once(char::is_whitespace)
        .and_then(|(code, _)| fault_code_kind(code))
        .unwrap_or(TrapKind::ProgramLogic);
    exit_class(kind)
}

/// [`abort_exit_class`] as a process exit status, ready for
/// `std::process::exit`.
#[must_use]
pub fn abort_exit_status(reason: &str) -> i32 {
    i32::from(abort_exit_class(reason))
}

#[cfg(test)]
#[path = "trap_test.rs"]
mod tests;
