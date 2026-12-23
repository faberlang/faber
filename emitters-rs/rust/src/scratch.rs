//! Compiler-introduced locals of the Rust emitter.
//!
//! Every local the emitter invents (a generator's yield handle, a trapping
//! float cell's checked value, the binding of a union member arm, ...) is a
//! per-function hygiene temporary from [`radix_codegen_shared::hygiene::TempScope`],
//! never a hand-typed name: the name adapts to the function's
//! user bindings and starts at `0` in each function.
//!
//! Each [`Scratch`] role maps to one `(kind, key)` pair, so a role always
//! resolves to one name inside a function (a `cede` deep in a generator body
//! finds the handle the generator prelude declared). The kind letters the Rust
//! emitter leaves free are split by what keys them:
//!
//! - `x`: the [`Scratch`] roles, keyed by role.
//! - `q`: the dynamic `valor` match-arm binding, keyed by arm index.
//! - `w`: bindings keyed by the `DefId` of the local they serve (a `const ref`
//!   backing, an async `itera` cursor, a lockstep `itera` length); one local
//!   serves exactly one of them, so the keys never meet.
//! - `y`: the async `itera` step, keyed by the loop binder (the cursor takes
//!   the same key under `w`).

use crate::module::RustCodegen;

/// One compiler-introduced local with a fixed role inside a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scratch {
    /// Sync generator: the shared slot an item is parked in.
    Slot,
    /// Generator yield handle (sync `Yield`, async shared cursor).
    Yield,
    /// Async generator: the pending pull request answered by one `cede`.
    Request,
    /// Async generator: the consumer-side cursor handle.
    Cursor,
    /// Async generator: the producer thread's owner of the shared state.
    Finish,
    /// Async generator: the producer's final result.
    Result,
    /// Value stored through a `RefCell` shared cell.
    SharedStore,
    /// Typed float value of a `format` layout.
    Value,
    /// Checked float value of a trapping cell store or conversion.
    Cell,
    /// Float operand of a checked float-to-integer conversion.
    Float,
    /// Member payload bound by one arm of a union wrapper `match`.
    UnionMember,
    /// Value written into every member of a union field assignment.
    UnionValue,
    /// Payload field bound by a commune field arm.
    SharedField,
    /// `reducta`: the borrowed source tensor.
    ReduceSource,
    /// `reducta`: the running accumulator.
    ReduceAcc,
    /// `reducta`: whether `max`/`min` has seen an element.
    ReduceSeen,
    /// `reducta`: the flat row-major position.
    ReducePosition,
    /// `reducta`: the element at the flat position.
    ReduceElement,
    /// `reducta`: the source's runtime extents.
    ReduceDims,
    /// `reducta`: the flat position left to split into coordinates.
    ReduceRest,
    /// `reducta`: the evaluated term.
    ReduceTerm,
    /// `reducta`: the evaluated `pro` group key.
    ReduceKey,
    /// `reducta`: the coordinates of the running arg-extremum winner.
    ReduceWinner,
    /// Sort expression: the collected `(key, element)` rows.
    SortRows,
    /// Sort expression: one element while its key is computed.
    SortElement,
    /// Scan source tensor borrowed while its logical elements are flattened.
    ScanSource,
    /// Scan's row-major source elements.
    ScanData,
    /// Scan output elements.
    ScanOutput,
    /// Scan's runtime shape.
    ScanDims,
    /// Scan traversal position (distinct from the source index for reverse order).
    ScanPosition,
    /// Scan source index whose prefix is currently computed.
    ScanIndex,
    /// Scan's remaining flat index while deriving coordinates.
    ScanRest,
    /// Scan element at the current source index.
    ScanElement,
    /// Scan term value for the current source element.
    ScanValue,
    /// Scan's ungrouped accumulator.
    ScanAcc,
    /// Scan's grouped accumulator map.
    ScanGroups,
    /// Scan's current group key.
    ScanKey,
    /// Scan's current prefix value.
    ScanCurrent,
    /// Scan's next prefix value.
    ScanNext,
    /// Record↔genus conversion: the evaluated source the fields clone from.
    RecordConversionSource,
    /// `reducta`: the once-evaluated lower endpoint of a written range source.
    ReduceRangeStart,
    /// `reducta`: the once-evaluated upper endpoint of a written range source.
    ReduceRangeEnd,
    /// `reducta`: the once-evaluated step of a written range source.
    ReduceRangeStep,
    /// `reducta`: the ruled walk's current cursor.
    ReduceRangeCursor,
    /// `reducta`: the ruled walk's candidate successor.
    ReduceRangeSuccessor,
    /// `reducta`: the ruled walk's admission predicate parameter.
    ReduceRangeVisit,
    /// Accumulated text while emitting a long concatenation.
    TextConcat,
}

impl Scratch {
    /// The hygiene `(kind, key)` this role is allocated under.
    pub(crate) const fn kind_key(self) -> (char, u32) {
        match self {
            Self::Slot => ('x', 0),
            Self::Yield => ('x', 1),
            Self::Request => ('x', 2),
            Self::Cursor => ('x', 3),
            Self::Finish => ('x', 4),
            Self::Result => ('x', 5),
            Self::SharedStore => ('x', 6),
            Self::Value => ('x', 7),
            Self::Cell => ('x', 8),
            Self::Float => ('x', 9),
            Self::UnionMember => ('x', 10),
            Self::UnionValue => ('x', 11),
            Self::SharedField => ('x', 12),
            Self::ReduceSource => ('x', 13),
            Self::ReduceAcc => ('x', 14),
            Self::ReduceSeen => ('x', 15),
            Self::ReducePosition => ('x', 16),
            Self::ReduceElement => ('x', 17),
            Self::ReduceDims => ('x', 18),
            Self::ReduceRest => ('x', 19),
            Self::ReduceTerm => ('x', 20),
            Self::ReduceKey => ('x', 21),
            Self::ReduceWinner => ('x', 22),
            Self::SortRows => ('x', 23),
            Self::SortElement => ('x', 24),
            Self::ScanSource => ('x', 25),
            Self::ScanData => ('x', 26),
            Self::ScanOutput => ('x', 27),
            Self::ScanDims => ('x', 28),
            Self::ScanPosition => ('x', 29),
            Self::ScanIndex => ('x', 30),
            Self::ScanRest => ('x', 31),
            Self::ScanElement => ('x', 32),
            Self::ScanValue => ('x', 33),
            Self::ScanAcc => ('x', 34),
            Self::ScanGroups => ('x', 35),
            Self::ScanKey => ('x', 36),
            Self::ScanCurrent => ('x', 37),
            Self::ScanNext => ('x', 38),
            Self::RecordConversionSource => ('x', 39),
            Self::ReduceRangeStart => ('x', 40),
            Self::ReduceRangeEnd => ('x', 41),
            Self::ReduceRangeStep => ('x', 42),
            Self::ReduceRangeCursor => ('x', 43),
            Self::ReduceRangeSuccessor => ('x', 44),
            Self::ReduceRangeVisit => ('x', 45),
            Self::TextConcat => ('x', 46),
        }
    }
}

impl RustCodegen<'_> {
    /// The local `role` names in the function being emitted.
    pub(crate) fn scratch(&self, role: Scratch) -> String {
        let (kind, key) = role.kind_key();
        self.temp_name(kind, key)
    }
}
