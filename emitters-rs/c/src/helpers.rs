//! Runtime-header selection and conservative arena discovery for emitted C.
//!
//! Expression, statement, and declaration emitters accumulate requirements in a pass-local
//! `Support`. Its output is include text plus an allocation predicate, not helper definitions:
//! `runtime/c/faber.h` supplies header-only support, while `genus.rs`, `enumeration.rs`, and
//! `closure.rs` synthesize program-specific functions. No header is read, copied, or written here.
//!
//! Requests only grow within a pass; repeated facilities collapse and admitted leaf headers are
//! emitted in lexical prefix order after `faber.h`. Callers must request every facility their
//! text names. The accumulator does not validate generated calls, check header availability, or
//! return diagnostics for missing requests; its infallible interface is bookkeeping, not admission.
//!
//! `lib.rs` collects requirements through body and synthesized-helper emission before writing
//! includes. Possible allocation drives its second pass with the hidden arena ABI. This decision
//! is facility-level, not a control-flow or reachability proof: even uncalled emitted bodies can
//! request an arena. A package-forced arena independently requires header declarations but does
//! not change local allocation discovery. No files, processes, or global caches are involved.

use crate::ty::{Elem, TensorElem};
use std::collections::BTreeSet;

/// One runtime facility named by emitted declarations or expressions.
///
/// Rows select header inclusion and allocation requirements; they do not selectively emit runtime
/// definitions. A row is a compile-time dependency, not an effect annotation on an `Operand`:
/// allocation discovery and source evaluation ordering use different facts. Leaf prefixes must
/// come from the declared route table, not arbitrary source text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Helper {
    /// Exact-integer and shared carrier declarations, without allocation.
    Types,
    /// Trap and error-channel support, without arena allocation.
    Trap,
    /// Text carrier declarations; does not itself request text construction.
    Text,
    /// Arena allocation, including direct `faber_alloc` calls.
    Arena,
    /// Text concatenation producing arena-owned text.
    Concat,
    /// Stored integer formatting producing arena-owned text.
    IntText,
    /// Exact-intermediate integer formatting producing arena-owned text.
    ExactText,
    /// Joining shown text fragments into arena-owned text.
    Join,
    /// Quoting text for aggregate display into arena-owned text.
    Quoted,
    /// Regex carrier construction and its dialect scanner; construction allocates in the arena.
    Regex,
    /// Tagged dynamic-value tree construction and display, backed by the current arena.
    Dynamic,
    /// Runtime Magnus arbitrary-precision integer values; construction and arithmetic allocate.
    BigInt,
    /// A concrete element family and operation; allocation depends on the operation.
    List(Elem, ListOp),
    /// A concrete tensor element family; unlike arena collections it allocates on the C heap.
    Tensor(TensorElem),
    /// Elementwise, scalar-lift and matrix-product arithmetic over a float tensor family.
    TensorArith(TensorElem),
    /// A unary libm lift over a float tensor family.
    TensorMath(TensorElem, &'static str),
    /// Exact integer magnitude into the unsigned result family.
    TensorAbsInt(TensorElem, TensorElem),
    /// The exact whole-tensor sum over a float tensor family, rounded once at the store.
    TensorSum(TensorElem),
    /// The checked exact whole-tensor integer sum in the shared exact window.
    TensorExactSum(TensorElem),
    /// The binary64 whole-tensor mean; an empty tensor yields NaN.
    TensorMean(TensorElem),
    /// The whole-tensor binary64 extremum fold (`max`/`min`), with plain and optional forms.
    TensorExtremum(TensorElem, &'static str),
    /// Exact integer whole-tensor extremum.
    TensorIntegerExtremum(TensorElem, &'static str),
    /// The binary64 Euclidean norm of a whole tensor.
    TensorNorm(TensorElem),
    /// The opt-in copy-into move over a tensor family: writes into the target's existing storage.
    TensorCopy(TensorElem),
    /// The opt-in materialized transpose, which allocates fresh storage on the C heap.
    TensorTranspose(TensorElem),
    /// Canonical blockwise binary32/binary64 grid reductions and their worker dispatch.
    GridReduce,
    /// Host lane-launch chunk pool, per-chunk write logs and their publication.
    LaneLaunch,
    /// Checked exact integer addition.
    Add,
    /// Checked exact integer subtraction.
    Sub,
    /// Checked native range-counter advancement.
    RangeAdvanceI64,
    /// Checked exact integer multiplication.
    Mul,
    /// Checked exact integer division with floor semantics, not float true division.
    Div,
    /// Checked exact integer remainder paired with floor division.
    Rem,
    /// Bitwise `∧ ∨ ⊻ ∼` and the shifts, all exact and range-checked.
    Bitwise,
    /// The integer methods `abs`, `signum`, `minimus`, `maximus`, `potentia`.
    IntMethod,
    /// `≈` / `≉` tolerance equality (`approx_int`, `approx_f64`).
    Approx,
    /// Range checking an integer value without treating it as an authored store.
    FitI64,
    /// The signed 64-bit integer store boundary.
    StoreI64,
    /// `faber_store_<w>` / `faber_fit_<w>` for the sized integers.
    SizedStore,
    /// Signed 64-bit addition fast path with an overflow flag.
    AddO,
    /// Signed 64-bit subtraction fast path with an overflow flag.
    SubO,
    /// Signed 64-bit multiplication fast path with an overflow flag.
    MulO,
    /// Signed 64-bit division fast path.
    FdivI64,
    /// Signed 64-bit remainder fast path with a provably safe divisor.
    FmodI64,
    /// Signed 64-bit remainder fast path with exact-retry cases.
    FmodO,
    /// Float arithmetic, rounding, and direct printing, classified as non-allocating.
    /// Formatting a float as arena-owned text instead needs `FloatText`.
    Float,
    /// A float's text in the arena.
    FloatText,
    /// Text operations that allocate their result (`faber_text_trim`, …).
    TextAlloc,
    /// Text operations that only read (`faber_text_length`, …).
    TextRead,
    /// `faber_try_*` and `faber_conv_fail` (no allocation).
    Conv,
    /// The exact integer comparison helpers (`faber_int_lt`, …).
    IntCmp,
    /// The uncapped `faber_*_wide` helpers for modular-word arithmetic.
    Wide,
    /// The exact `d64` decimal helpers (`faber_dec_add`, `faber_dec_store`, …),
    /// which do not allocate.
    Decimal,
    /// `faber_dec_fmt`: a decimal's text in the arena.
    DecimalText,
    /// A list elementwise operator (`faber_list_<e>_<op>_lift_pair`, …),
    /// which allocates its result list.
    ListLift,
    /// `faber_try_ascii_pack`: the fixed-width radix digits, which allocate
    /// their result text.
    AsciiPack,
    /// A declared leaf prefix whose `<prefix>.h` is included once after `faber.h`.
    /// This row alone does not request allocation; route emission separately requests `Arena`.
    LeafHeader(&'static str),
}

/// One requirement within a concrete list family (`faber_list_<elem>_<op>`).
///
/// `New`, `Of`, `Push`, and `Show` count as allocating even if a particular runtime call would
/// reuse storage. Struct naming, indexing, and replacement do not require allocation by themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ListOp {
    /// The list storage declaration, without constructing a list.
    Struct,
    /// Construction of an empty list in the arena.
    New,
    /// Construction or copying of element storage in the arena.
    Of,
    /// Insertion that can grow arena-backed list storage.
    Push,
    /// Reading an element with runtime bounds checking.
    At,
    /// Replacing an existing element with runtime bounds checking.
    Set,
    /// List display producing arena-owned text.
    Show,
}

impl Helper {
    /// Whether requesting this facility requires an arena-capable emission pass.
    ///
    /// This is intentionally about possible allocation, not whether a particular call allocates.
    /// It neither observes the runtime nor recursively inspects other facility rows. Typed list
    /// operations receive the same decision for every element class. A new facility needs an
    /// explicit ABI decision here as well as a runtime implementation.
    fn allocates(self) -> bool {
        match self {
            Helper::Arena
            | Helper::Concat
            | Helper::IntText
            | Helper::ExactText
            | Helper::Join
            | Helper::Quoted
            | Helper::FloatText
            | Helper::DecimalText
            | Helper::ListLift
            | Helper::AsciiPack
            | Helper::TextAlloc
            | Helper::Regex
            | Helper::Dynamic
            | Helper::BigInt
            | Helper::List(_, ListOp::New | ListOp::Of | ListOp::Push | ListOp::Show) => true,
            Helper::Types
            | Helper::Trap
            | Helper::Text
            | Helper::List(_, ListOp::Struct | ListOp::At | ListOp::Set)
            | Helper::LeafHeader(_)
            | Helper::Add
            | Helper::Sub
            | Helper::RangeAdvanceI64
            | Helper::Mul
            | Helper::Div
            | Helper::Rem
            | Helper::Bitwise
            | Helper::IntMethod
            | Helper::Approx
            | Helper::FitI64
            | Helper::StoreI64
            | Helper::SizedStore
            | Helper::AddO
            | Helper::SubO
            | Helper::MulO
            | Helper::FdivI64
            | Helper::FmodI64
            | Helper::FmodO
            | Helper::TextRead
            | Helper::Conv
            | Helper::IntCmp
            | Helper::Wide
            | Helper::Decimal
            | Helper::Float
            | Helper::Tensor(_)
            | Helper::TensorArith(_)
            | Helper::TensorMath(_, _)
            | Helper::TensorAbsInt(_, _)
            | Helper::TensorSum(_)
            | Helper::TensorExactSum(_)
            | Helper::TensorMean(_)
            | Helper::TensorExtremum(_, _)
            | Helper::TensorIntegerExtremum(_, _)
            | Helper::TensorNorm(_)
            | Helper::TensorCopy(_)
            | Helper::TensorTranspose(_)
            | Helper::GridReduce
            | Helper::LaneLaunch => false,
        }
    }
}

/// Pass-local accumulator of runtime requirements, initially empty and non-allocating.
///
/// Requests are monotone: no facility is removed during a pass. Standard-name requests can require
/// `faber.h` without a helper row; concrete rows additionally participate in allocation discovery.
/// A nonempty include result therefore does not imply `uses_arena() == true`. Create a fresh
/// accumulator when repeating emission with a different arena ABI; no requirements are shared
/// between passes and neither query drains this state.
#[derive(Default)]
pub(crate) struct Support {
    /// The program uses something the header declares: a runtime function,
    /// or a standard name it includes (`int64_t`, `printf`, `bool`).
    used: bool,
    /// Deduplicated facility rows; sorted iteration keeps emitted leaf includes deterministic.
    helpers: BTreeSet<Helper>,
}

impl Support {
    /// Require `faber.h` for integer types and macros, without marking allocation.
    pub(crate) fn need_ints(&mut self) {
        self.used = true;
    }

    /// Require the standard declarations included by `faber.h`, for example `printf`.
    /// Does not request text formatting or mark allocation; no separate stdio include is emitted.
    pub(crate) fn need_stdio(&mut self) {
        self.used = true;
    }

    /// Require `faber.h` for `bool`, without marking allocation.
    pub(crate) fn need_bool(&mut self) {
        self.used = true;
    }

    /// Record a facility and require the runtime header; repeated requests are harmless.
    /// The caller is responsible for matching the row to the generated code's actual needs.
    /// `LeafHeader` names are trusted and later interpolated verbatim; obtain them from
    /// `leaf_routes::declared_prefix` rather than unvalidated route text.
    pub(crate) fn need(&mut self, helper: Helper) {
        self.used = true;
        self.helpers.insert(helper);
    }

    /// Whether Magnus list storage needs its generated family declaration.
    pub(crate) fn has_magnus_list_family(&self) -> bool {
        self.helpers
            .contains(&Helper::List(Elem::BigInt, ListOp::Struct))
    }

    /// Whether regex runtime support was requested by emitted code.
    pub(crate) fn uses_regex(&self) -> bool {
        self.helpers.contains(&Helper::Regex)
    }

    /// Whether any requested facility may allocate and therefore requires the hidden arena ABI.
    /// Empty requirements and standard-header-only requests return `false`. A separately forced
    /// package ABI is not recorded here and does not change this discovery result.
    pub(crate) fn uses_arena(&self) -> bool {
        self.helpers.iter().any(|helper| helper.allocates())
    }

    /// The distinct tensor list families any recorded list facility names, in
    /// the set's deterministic order and one row per C family: checked and
    /// modular word tensors share a carrier, so their rows collapse.
    pub(crate) fn tensor_list_families(&self) -> Vec<Elem> {
        let mut families: Vec<Elem> = self
            .helpers
            .iter()
            .filter_map(|helper| match helper {
                Helper::List(elem @ Elem::Tensor(_), _) => Some(*elem),
                _ => None,
            })
            .map(|elem| match elem {
                Elem::Tensor(element) => Elem::Tensor(element.family()),
                other => other,
            })
            .collect();
        families.sort();
        families.dedup();
        families
    }

    /// The distinct nested-list element families any recorded list facility
    /// names, in the set's deterministic order. A nested family instantiates
    /// its own template over the inner family's pointer, so the declarations
    /// writer collects them here rather than from the genus tables.
    pub(crate) fn nested_list_families(&self) -> Vec<Elem> {
        let mut families: Vec<Elem> = self
            .helpers
            .iter()
            .filter_map(|helper| match helper {
                Helper::List(elem @ Elem::Nested(_), _) => Some(*elem),
                _ => None,
            })
            .collect();
        families.sort();
        families.dedup();
        families
    }

    /// Build runtime include directives and an include-path note without reading any files.
    ///
    /// Returns empty text only when no facility was requested and `arena` is false. A forced
    /// package arena requires `faber.h` for signatures even in a locally non-allocating module.
    /// Declared leaf headers follow it once per prefix in sorted order. This does not supply
    /// header contents, test header availability, or invoke a compiler. It also does not turn the
    /// arena ABI on: `arena` must describe the signatures chosen by the enclosing pass. The
    /// result is a deterministic snapshot and querying it does not consume the requirements.
    pub(crate) fn text(&self, arena: bool) -> String {
        if !self.used && !arena {
            return String::new();
        }
        let mut out = "/* Generated by radix; do not edit. Needs the Faber C runtime header:\n   compile with -I <runtime>/c (runtime/c in the Faber tree). */\n#include \"faber.h\"\n".to_owned();
        // Leaf wrappers depend on runtime carriers and arena declarations, so their headers
        // follow faber.h even when their prefix would sort before it.
        if self.helpers.contains(&Helper::Regex) {
            out.push_str("#include \"faber_regex.h\"\n");
        }
        if self.helpers.contains(&Helper::GridReduce) {
            out.push_str("#include \"faber_grid_reduce.h\"\n");
        }
        if self.helpers.contains(&Helper::LaneLaunch) {
            out.push_str("#include \"faber_lane_launch.h\"\n");
        }
        if self.helpers.contains(&Helper::BigInt) {
            out.push_str("#include \"faber_magnus.h\"\n");
        }
        for helper in &self.helpers {
            if let Helper::LeafHeader(prefix) = helper {
                out.push_str("#include \"");
                out.push_str(&crate::leaf_routes::route_header(prefix));
                out.push_str("\"\n");
            }
        }
        for helper in &self.helpers {
            if let Helper::Tensor(elem) = helper {
                out.push_str(&format!(
                    "FABER_TENSOR({}, {})\n",
                    elem.marker(),
                    elem.c_type()
                ));
            }
        }
        for helper in &self.helpers {
            match helper {
                Helper::TensorArith(elem) => out.push_str(&format!(
                    "FABER_TENSOR_ARITH({}, {})\n",
                    elem.marker(),
                    elem.c_type()
                )),
                Helper::TensorMath(elem, name) => {
                    let suffix = if *elem == TensorElem::Float32 {
                        "f"
                    } else {
                        ""
                    };
                    out.push_str(&format!(
                        "FABER_TENSOR_MATH({}, {}, {}, {}{}(a))\n",
                        elem.marker(),
                        elem.c_type(),
                        name,
                        name,
                        suffix
                    ));
                }
                Helper::TensorAbsInt(input, output) => {
                    let signed = matches!(
                        input,
                        TensorElem::Int
                            | TensorElem::Sized(
                                crate::ty::IntWidth::I8
                                    | crate::ty::IntWidth::I16
                                    | crate::ty::IntWidth::I32
                            )
                    );
                    let expr = if signed {
                        "a < 0 ? (uint64_t)(-(a + 1)) + 1 : (uint64_t)a"
                    } else {
                        "a"
                    };
                    out.push_str(&format!(
                        "FABER_TENSOR_ABS_INT({}, {}, {}, {})\n",
                        input.marker(),
                        output.marker(),
                        input.c_type(),
                        expr
                    ));
                }
                Helper::TensorSum(elem) => {
                    out.push_str(&format!("FABER_TENSOR_SUM({})\n", elem.marker()));
                }
                Helper::TensorExactSum(elem) => {
                    out.push_str(&format!("FABER_TENSOR_EXACT_SUM({})\n", elem.marker()));
                }
                Helper::TensorMean(elem) => {
                    out.push_str(&format!("FABER_TENSOR_MEDIA({})\n", elem.marker()));
                }
                Helper::TensorExtremum(elem, direction) => {
                    let op = if *direction == "max" { "fmax" } else { "fmin" };
                    out.push_str(&format!(
                        "FABER_TENSOR_EXTREMUM({}, {direction}, {op})\n",
                        elem.marker()
                    ));
                }
                Helper::TensorIntegerExtremum(elem, direction) => {
                    let cmp = if *direction == "max" { ">" } else { "<" };
                    let opt = if elem.c_type() == "uint64_t" {
                        "faber_opt_u64"
                    } else {
                        "faber_opt_i64"
                    };
                    out.push_str(&format!(
                        "FABER_TENSOR_INTEGER_EXTREMUM({}, {}, {direction}, {cmp}, {opt})\n",
                        elem.marker(),
                        elem.c_type()
                    ));
                }
                Helper::TensorNorm(elem) => {
                    out.push_str(&format!("FABER_TENSOR_NORM({})\n", elem.marker()));
                }
                Helper::TensorCopy(elem) => {
                    out.push_str(&format!(
                        "FABER_TENSOR_COPY({}, {})\n",
                        elem.marker(),
                        elem.c_type()
                    ));
                }
                Helper::TensorTranspose(elem) => out.push_str(&format!(
                    "FABER_TENSOR_TRANSPOSE({}, {})\n",
                    elem.marker(),
                    elem.c_type()
                )),
                _ => {}
            }
        }
        out.push('\n');
        out
    }
}
