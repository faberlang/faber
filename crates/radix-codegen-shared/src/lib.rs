//! Shared contracts and text mechanics for compiler output leaves.
//!
//! This crate accepts HIR, matching type/symbol arenas, and pre-rendered target
//! text. It owns the HIR-to-source `Codegen` trait, structured emission errors,
//! rejection gates, naming utilities, and syntax-neutral frame/writer mechanics.
//! It does not parse, analyze, lower HIR to MIR, orchestrate module compilation,
//! write output files, or invoke host toolchains. Normal dependencies stay below
//! the semantic coordinator and module driver so leaf emitters can reuse it.
//!
//! Callers must keep HIR IDs, symbols, type IDs, and any extra emitter metadata
//! from one coherent analysis. Bare HIR is not proof of successful typechecking.
//! Shared gates return `CodegenError`; the driver renders diagnostics and decides
//! whether output may proceed. Admission of a target identity is separate from
//! compiled-in availability and complete backend support.
//!
//! `CodeWriter` owns an in-memory string and indentation state, not target syntax.
//! Ordinary writes indent nonblank line starts; raw writes bypass indentation.
//! Marks support caller-disciplined rollback on the same writer. Scoped helpers
//! balance one indentation increment on normal return only, not during unwinding.
//! Conversion probes also retain thread-local observations; other utility effects
//! are documented at their module boundaries. See `radix-module` codegen dispatch
//! for analyzed input routing, `radix-hir-c` for a source consumer, and
//! `radix-mir-lower` for the separate execution-shaped lowering boundary.

/// External emitter protocol operation selection.
pub mod emitter_operation;

/// Authored raw-bits and conversion-shape admission checks.
pub mod bits_gate;
/// Breakable scope frames and pass-through continue bookkeeping.
pub mod breakable;
/// Carried-state reduction admission for HIR source emitters.
pub mod carried_reduce_gate;
/// The single renderer and request rule for a program's generated `--help` text.
pub mod cli_help;
/// Target-neutral CLI metadata copied from analysis for leaf emitters.
pub mod cli_ir;
/// Complex floating-point (`complex<T>`, `cf32`, `cf64`) admission checks.
pub mod complex_gate;
/// Thread-local conversion-arm observations for measurement consumers.
pub mod conversio_arm;
/// Decimal carrier parsing, rounding, and borrowed HIR shape probes.
pub mod decimal;
/// Exact-type classification of an entry tail as a process status.
pub mod entry_exit;
/// Conservative exact integer interval and intermediate-envelope analysis for HIR source emitters.
pub mod exact_int_envelope;
/// Materializing first-class `for` head guards (`while` / `until` / `if`) for source emitters.
pub mod for_guards;
/// Output surface style policy for Faber source re-emission (`preserve`, `canonical`, `compact`).
pub mod format_style;
/// Text-only structured branch, switch, and loop frame builders.
pub mod frame;
/// Resolved byte-order hint classification and first-match selection.
pub mod hints;
/// Target-neutral host-emission policy and worker counts.
pub mod host_emission;
/// Conservative admission query for shared host lane-loop execution.
pub mod host_lane;
/// Target-neutral policy for emitted host-program worker counts.
pub mod host_worker_count;
/// Compiler-inserted spellings and per-function temporary allocation.
pub mod hygiene;
/// Lossy identifier cleanup and bounded static-name selection.
pub mod ident;
/// Target-neutral admission checks for function roles that require parallel lowering.
pub mod kernel_admission;
/// Read-only structural selection of top-level lane regions in analyzed HIR.
pub mod lane_region;
/// Native effect route collection and declared-target admission.
pub mod leaf_gate;
/// Whole-type-arena admission for insertion-ordered ledger maps.
pub mod ledger_gate;
/// Common library-file stems and relative ESM specifier derivation.
pub mod library_module;
/// Interval-index list-window admission for typed HIR.
pub mod list_window_gate;
/// Typed HIR recognition and refusal of selected list operator shapes.
pub mod lista_lift_gate;
/// HIR declaration spelling recovery and lexical binding classification.
pub mod names;
/// Non-native bit-packed integer width (`u1`–`u63`, `i2`–`i63`) admission checks.
pub mod non_native_int_gate;
/// 4 KiB page-aligned buffer (`p1`–`p32` / `pages[N]`) admission checks.
pub mod pages_gate;
/// Parameterized fixed-point decimal (`decimal[S]` / `decimal[W, S]`) admission checks.
pub mod param_decimal_gate;
/// Parameterized binary float (`float[E, M]` / `float[S, E, M]`) admission checks.
pub mod param_float_gate;
/// Type admission and unlowered ranged-value rejection; see the module contracts.
pub mod ranged_int_gate;
/// Reduction binder-conversion admission for HIR source emitters.
pub mod reduction_binder_conversion_gate;
/// Shared runtime call-label vocabulary; see the owning module.
pub mod runtime_api;
/// Symbolic integer detection in rooted type graphs.
pub mod symbolic_int_gate;
/// Typed tensor-operation admission; see the owning gate.
pub mod tensor_lift_gate;
/// HIR termination-shape predicates for emitter control glue.
pub mod terminates;
/// Shared decoding of Faber text-literal payloads.
pub mod text_literal;
/// Unbounded integer carrier and literal rejection checks.
pub mod unbounded_gate;
mod unbounded_range_gate;
/// Shared construction of target-specific unsupported-form errors.
pub mod unsupported;
/// Multi-word types now unify with `bits[32 * N]` and share [`bits_gate`].
/// Surface-reshaping policy for Faber source re-emission, owned by [`format_style`].
pub use format_style::FormatStyle;
/// Target-neutral generated-host emission policy.
pub use host_emission::{HostEmissionOptions, HostEnvironment};
/// Target-neutral generated-host worker policy.
pub use host_worker_count::HostWorkerCount;
/// Literal payload decoding, owned by [`text_literal`].
pub use text_literal::unescape_faber_text;
/// Poisoned-HIR detection before a leaf produces output.
pub mod validation;

use radix_diagnostics::DiagnosticArg;
use radix_hir::HirModule;
use radix_lexer::Interner;
use radix_types::TypeTable;

/// Reader-locale intrinsic spelling projected into a target emitter.
///
/// The locale pack owns the mapping from canonical registry names to reader
/// spellings; codegen leaves consume this one narrow contract when installed.
pub trait IntrinsicSurface {
    /// Surface spelling for one canonical intrinsic name, or `None` when the
    /// adapter has no row for it.
    fn intrinsic_surface(&self, canonical: &str) -> Option<String>;
}

/// A byte position and formatting state captured by [`CodeWriter::mark`].
///
/// Valid only for rollback on its originating writer while the saved prefix
/// remains intact. No writer identity or snapshot text is stored or checked.
#[derive(Clone, Copy, Debug)]
pub struct WriterMark {
    len: usize,
    indent: usize,
    at_line_start: bool,
}

/// Indentation-aware code writer.
///
/// Accumulates owned UTF-8 text with four-space indentation by default.
///
/// It has no syntax validation or I/O effects. Manual indentation and callback
/// line endings remain the caller's responsibility; consuming finalization
/// returns exactly the accumulated text without appending a newline.
pub struct CodeWriter {
    buffer: String,
    indent: usize,
    indent_str: &'static str,
    at_line_start: bool,
}

impl CodeWriter {
    /// Create an empty writer using four-space indentation.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buffer: String::new(),
            indent: 0,
            indent_str: "    ",
            at_line_start: true,
        }
    }

    /// Consume the writer and return its exact text, including any trailing newline.
    ///
    /// No final newline or syntax validation is added.
    #[must_use]
    pub fn finish(self) -> String {
        self.buffer
    }

    /// Borrow the accumulated source text without finishing emission.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.buffer
    }

    /// Capture the writer position so a speculative emission can be undone.
    #[must_use]
    pub fn mark(&self) -> WriterMark {
        WriterMark {
            len: self.buffer.len(),
            indent: self.indent,
            at_line_start: self.at_line_start,
        }
    }

    /// Truncate to `mark`'s byte offset and restore its indentation/line state.
    ///
    /// Use only marks from this writer whose saved prefix is still intact.
    /// Marks are not tagged with writer identity; a mark beyond the current end
    /// cannot restore lost text, and validity is not checked before truncation.
    ///
    /// # Panics
    ///
    /// Panics if the saved offset is below the current length but not a UTF-8
    /// boundary, possible when a mark from unrelated or rewritten text is used.
    pub fn rewind(&mut self, mark: WriterMark) {
        self.buffer.truncate(mark.len);
        self.indent = mark.indent;
        self.at_line_start = mark.at_line_start;
    }

    /// Write text verbatim without applying block indentation on embedded newlines.
    ///
    /// Use for literal payloads (`«…»`, `` `…` ``) whose interior newlines must
    /// not pick up the surrounding block indent level. No leading indentation
    /// is inserted either. Line-start state becomes `s.ends_with('\n')`, including
    /// false for empty input; callers must account for that raw-write behavior.
    pub fn write_raw(&mut self, s: &str) {
        self.buffer.push_str(s);
        self.at_line_start = s.ends_with('\n');
    }

    /// Write text while applying indentation at each line start.
    ///
    /// Newlines do not themselves receive indentation. The next non-newline
    /// character triggers the pending indentation, which avoids trailing spaces
    /// on intentionally blank lines.
    pub fn write(&mut self, s: &str) {
        for c in s.chars() {
            if c == '\n' {
                self.buffer.push('\n');
                self.at_line_start = true;
            } else {
                if self.at_line_start {
                    for _ in 0..self.indent {
                        self.buffer.push_str(self.indent_str);
                    }
                    self.at_line_start = false;
                }
                self.buffer.push(c);
            }
        }
    }

    /// Write preformatted [`std::fmt::Arguments`] through the same line policy.
    pub fn writef(&mut self, args: std::fmt::Arguments<'_>) {
        let s = format!("{args}");
        self.write(&s);
    }

    /// Write `s` with ordinary indentation, then append one newline.
    ///
    /// Embedded newlines follow [`Self::write`]; a newline already at the end of
    /// `s` is not removed, so this can deliberately create a blank line.
    pub fn writeln(&mut self, s: &str) {
        self.write(s);
        self.write("\n");
    }

    /// Write an empty line.
    pub fn newline(&mut self) {
        self.write("\n");
    }

    /// Remove one final newline when embedding a statement in an expression.
    pub fn strip_final_newline(&mut self) {
        if self.buffer.ends_with('\n') {
            self.buffer.pop();
            self.at_line_start = self.buffer.is_empty() || self.buffer.ends_with('\n');
        }
    }

    /// End the current line unless the writer already sits at a line start.
    pub fn ensure_line_start(&mut self) {
        if !self.at_line_start {
            self.newline();
        }
    }

    /// Increase indentation depth by one for future line starts.
    ///
    /// Does not alter already-written text or insert whitespace immediately.
    ///
    /// # Panics
    ///
    /// With overflow checks enabled, panics if the `usize` depth is exhausted.
    pub fn indent(&mut self) {
        self.indent += 1;
    }

    /// Decrease indentation for subsequent lines.
    ///
    /// At depth zero this is a no-op, avoiding underflow after a mismatched
    /// manual `dedent`. Structural correctness still belongs to the caller.
    pub fn dedent(&mut self) {
        if self.indent > 0 {
            self.indent -= 1;
        }
    }

    /// Run a closure with one extra indentation level.
    ///
    /// Increments once, calls `f` once, and decrements once on normal return.
    /// Keep manual depth changes inside `f` balanced if the original depth must
    /// be restored. Panics are not caught: unwinding skips the final decrement.
    pub fn indented<F>(&mut self, f: F)
    where
        F: FnOnce(&mut Self),
    {
        self.indent();
        f(self);
        self.dedent();
    }

    /// Write a brace-delimited block with a scoped indented body.
    ///
    /// The helper is intentionally punctuation-only: it fits Rust, TypeScript,
    /// and Go-style blocks, while targets with different delimiters can compose
    /// `writeln`, `indented`, and `write` directly. Calls `f` once via
    /// [`Self::indented`] and appends no newline after `}`. The callback must
    /// finish its last body line if the closing brace belongs on a new line;
    /// panic and indentation behavior are the same as `indented`.
    pub fn block<F>(&mut self, f: F)
    where
        F: FnOnce(&mut Self),
    {
        self.writeln("{");
        self.indented(f);
        self.write("}");
    }
}

impl Default for CodeWriter {
    fn default() -> Self {
        Self::new()
    }
}

/// Formatted-writing shorthand for [`CodeWriter`].
///
/// Backend code uses this macro at call sites where standard `write!` syntax
/// reads better than constructing `format_args!` manually, while still routing
/// through [`CodeWriter::write`] for line-start indentation.
#[macro_export]
macro_rules! write_code {
    ($w:expr_2021, $($arg:tt)*) => {
        $w.writef(format_args!($($arg)*))
    };
}

/// Backend emission error after semantic analysis has completed.
///
/// Codegen errors are intentionally narrower than semantic diagnostics. They
/// represent target gaps, unsupported lowering combinations, or internal
/// pipeline violations discovered while emitting source. The error itself does
/// not render a diagnostic or preserve a span; driver adapters decide reporting.
/// User-facing type and name errors should normally precede this boundary.
#[derive(Debug)]
pub struct CodegenError {
    /// Human-readable emission failure suitable for CLI diagnostic wrapping.
    pub message: String,
    /// Named facts for tests, tools, and diagnostic adapters.
    ///
    /// Issue/target/construct keys are conventions of each producer, not enforced
    /// by the type. Empty means no structured facts were attached.
    pub args: Vec<DiagnosticArg>,
}

/// Suffix that marks an issue slug as a gap rather than a permanent refusal.
///
/// WHY: the corpus summary classifies a refusal by this suffix alone, so every
/// not-yet producer names its gap through [`not_yet_issue`] and no producer
/// repeats the suffix in its own literal.
pub const NOT_YET_ISSUE_SUFFIX: &str = "_not_yet";

/// Append [`NOT_YET_ISSUE_SUFFIX`] to an issue slug, once.
///
/// A slug that already ends in the suffix is returned unchanged, so a caller
/// may pass a frozen name through more than one layer without doubling it.
/// No other part of the slug is rewritten.
#[must_use]
pub fn not_yet_issue(issue: impl Into<String>) -> String {
    let issue = issue.into();
    if issue.ends_with(NOT_YET_ISSUE_SUFFIX) {
        issue
    } else {
        format!("{issue}{NOT_YET_ISSUE_SUFFIX}")
    }
}

/// Name of the named argument that carries a refusal's issue slug.
const ISSUE_ARG: &str = "issue";

/// Rewrite a built error's `issue` argument through [`not_yet_issue`].
///
/// For a crate whose `not_yet` helper wraps one shared constructor: build the
/// value once, then mark it, so the message keeps the wording the constructor
/// chose and only the named issue changes.
pub fn mark_not_yet(error: &mut CodegenError) {
    for arg in &mut error.args {
        if arg.name == ISSUE_ARG {
            arg.value = not_yet_issue(std::mem::take(&mut arg.value));
        }
    }
}

impl CodegenError {
    /// A feature this crate will never support (language rule, target or ABI
    /// limit, or operator ruling).
    #[must_use]
    pub fn impossible(message: impl Into<String>, args: Vec<DiagnosticArg>) -> Self {
        Self {
            message: message.into(),
            args,
        }
    }

    /// A valid feature this crate has not implemented yet.
    ///
    /// The `issue` argument, when present, is rewritten through
    /// [`not_yet_issue`] so every gap from this constructor is classified as a
    /// not-yet refusal. Callers pass the unsuffixed slug.
    #[must_use]
    pub fn not_yet(message: impl Into<String>, args: Vec<DiagnosticArg>) -> Self {
        let mut saw_issue = false;
        let mut args: Vec<DiagnosticArg> = args
            .into_iter()
            .map(|arg| {
                if arg.name == ISSUE_ARG {
                    saw_issue = true;
                    DiagnosticArg::new(arg.name, not_yet_issue(arg.value))
                } else {
                    arg
                }
            })
            .collect();
        if !saw_issue {
            args.push(DiagnosticArg::new(ISSUE_ARG, "codegen_unsupported_not_yet"));
        }
        Self {
            message: message.into(),
            args,
        }
    }
}

impl std::fmt::Display for CodegenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for CodegenError {}

/// Target backend contract for HIR-to-source emission.
///
/// Implementors receive the same semantic inputs: HIR for structure, the
/// [`TypeTable`] for resolved type decisions, and the [`Interner`] for
/// recovering source symbols. These must belong to the same successful analysis;
/// target-specific side tables, when required, are installed by the adapter on
/// the implementor. The trait itself does not establish analysis or availability.
///
/// Each implementor chooses its output carrier. `radix-module` codegen dispatch
/// adapts leaf outputs into the driver's output enum; that routing is not owned
/// by this crate. Emission does not imply host compilation or execution.
///
/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub trait Codegen {
    /// Backend-owned artifact returned on successful emission, usually source text
    /// with any target-specific metadata; not a compiled or executed program.
    type Output;

    /// Emit from coherent analyzed HIR, type arena, and interner.
    ///
    /// The caller must complete semantic checks and supply any extra metadata
    /// required by the implementation. Inputs are borrowed; output ownership is
    /// determined by [`Self::Output`]. No output-file or toolchain orchestration
    /// is prescribed by this interface.
    ///
    /// # Errors
    ///
    /// Returns [`CodegenError`] when a target gap, unsupported lowering
    /// combination, or internal pipeline violation is discovered during
    /// emission.
    fn generate(
        &self,
        hir: &HirModule,
        types: &TypeTable,
        interner: &Interner,
    ) -> Result<Self::Output, CodegenError>;
}

/// Raw-bits probes and refusals, owned by [`bits_gate`].
pub use bits_gate::{
    is_byte_text_conversion, list_text_conversion, list_width_change, reject_bits_type,
    reject_list_text_conversion, reject_list_width_decode,
};
/// Carried-state reduction admission, owned by [`carried_reduce_gate`].
pub use carried_reduce_gate::{
    carried_reduce_target_unsupported, carried_reduce_target_unsupported_named,
    reject_carried_reduce, reject_carried_reduce_named, shaped_compare_target_unsupported_named,
    shaped_conversion_target_unsupported_named, targeted_control_target_unsupported_named,
};
/// Complex floating-point admission, owned by [`complex_gate`].
pub use complex_gate::reject_complex_type;
/// Identifier and bounded-name policies, owned by [`ident`].
pub use ident::{
    SCALAR_LOOP_CANDIDATES, SCALAR_LOOP_FALLBACK, VALUE_JOIN_CANDIDATES, VALUE_JOIN_FALLBACK,
    sanitize_ident, sanitize_rust_module_ident, unclaimed_name,
};
/// Native leaf route collection and rejection, owned by [`leaf_gate`].
pub use leaf_gate::{
    collect_ad_routes, reject_unsupported_leaf, reject_unsupported_leaf_for_host,
    reject_unsupported_leaf_for_platform,
};
/// Ledger type admission, owned by [`ledger_gate`].
pub use ledger_gate::reject_ledger_type;
/// List-window admission, owned by [`list_window_gate`].
pub use list_window_gate::reject_list_window;
/// Non-native bit-packed integer admission, owned by [`non_native_int_gate`].
pub use non_native_int_gate::{reject_non_native_int_type, reject_wide_int_type};
/// Page-buffer type admission, owned by [`pages_gate`].
pub use pages_gate::reject_pages_type;
/// Parameterized fixed-point decimal admission, owned by [`param_decimal_gate`].
pub use param_decimal_gate::reject_param_decimal_type;
/// Parameterized binary float admission, owned by [`param_float_gate`].
pub use param_float_gate::reject_param_float_type;
/// Ranged-value rejection helpers, owned by [`ranged_int_gate`].
pub use ranged_int_gate::{
    reject_ranged_float_type, reject_ranged_int_type, reject_ranged_list_type,
    reject_unlowered_non_rational_types, reject_unlowered_value_types,
};
/// Reduction binder-conversion admission, owned by [`reduction_binder_conversion_gate`].
pub use reduction_binder_conversion_gate::{
    reduction_binder_conversion_target_unsupported,
    reduction_binder_conversion_target_unsupported_named, reject_reduction_binder_conversion,
    reject_reduction_binder_conversion_named,
};
/// Module-rooted symbolic integer admission, owned by [`symbolic_int_gate`].
pub use symbolic_int_gate::{reject_symbolic_int_type, symbolic_int_in_hir};
/// Tensor-operation rejection, owned by [`tensor_lift_gate`].
pub use tensor_lift_gate::{
    reject_emitter_owned_tensor_lift, reject_tensor_lift, reject_tensor_lift_with_emitter_policy,
};
/// Unbounded-integer rejection, owned by [`unbounded_gate`].
pub use unbounded_gate::{
    big_literal_unsupported, rational_target_unsupported, reject_rational_in_hir,
    reject_rational_route, reject_rational_type, reject_unbounded_integer, target_admits_rational,
};
/// Unbounded range loop admission, owned by [`unbounded_range_gate`].
pub use unbounded_range_gate::reject_unbounded_range_loop;
/// Recovery-expression checks, owned by [`validation`].
pub use validation::{find_error_expr_in_program, reject_hir_errors};

#[cfg(test)]
#[path = "not_yet_issue_test.rs"]
mod not_yet_issue_test;

#[cfg(test)]
#[path = "writer_test.rs"]
mod writer_tests;

mod space_loop_gate;
pub use space_loop_gate::{function_space_use_in_hir, reject_space_loop, space_loop_unsupported};
