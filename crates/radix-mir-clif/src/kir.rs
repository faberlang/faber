//! The KIR printer seam for Cranelift (the CPU device).
//!
//! Not implemented: every program is refused with
//! [`PrintError::NotImplemented`] after validation, and nothing is printed.
//! The unit that implements it is design unit 9a (the Cranelift KIR printer):
//! lane-grid, barrier-free, one-dimensional programs first, with `d64`,
//! records and faults (a fault writes the CPU status record), built and tested
//! against hand-written programs and the oracle. It must stay byte-identical
//! to the MIR runner, the CPU device's existing contract, and respect the CPU
//! engine's one-dimensional chunking. Unit 9b (user lane-kernel lowering and
//! the GPU cutover) is gated on it matching the runner across the lane corpus.

use radix_kir::printer::{PrintError, Printed, Printer, admit};
use radix_kir::{Program, Target, TargetKind};

const PRINTER: &str = "clif";

/// The Cranelift KIR printer.
#[derive(Debug, Clone, Copy, Default)]
pub struct ClifPrinter;

impl Printer for ClifPrinter {
    fn kind(&self) -> TargetKind {
        TargetKind::Cranelift
    }

    fn print(&self, program: &Program, target: &Target) -> Result<Printed, PrintError> {
        admit(program, target, self.kind(), PRINTER)?;
        Err(PrintError::not_implemented("printer", PRINTER))
    }
}
