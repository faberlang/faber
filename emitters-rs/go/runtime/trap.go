package rt

import (
	"fmt"
	"io"
	"os"
	"strings"
)

// The shared trap contract, as the runner and the Rust runtime package follow
// it: a Faber-raised failure owns its whole surface. It prints exactly one
// stderr line, `error: <text>`, and exits with the failure's sysexits class.
// The explicit program abort (`mori`, a failed `adfirma`) keeps its own
// `abort: <text>` line and exits with
// the class its reason selects. A native Go panic Faber did not raise keeps
// the runtime's own stderr and exit status, passed through untouched.
//
// KEEP IN SYNC: `radix/crates/radix-runtime-contract/src/trap.rs` (the
// authority table) and `radix/runtime/rust/src/contract/trap.rs` (the Rust
// runtime package's faithful copy). This module is a standalone Go module
// (stdlib only) and cannot import either.

// Exit classes of the contract (sysexits.h): a value that could not be
// converted is a data error, every other Faber-raised failure a program-logic
// failure.
const (
	// ExitConversion is EX_DATAERR: a failed conversion.
	ExitConversion = 65
	// ExitProgramLogic is EX_SOFTWARE: the program broke its own contract,
	// and the class of every failure that fits no other row.
	ExitProgramLogic = 70
)

// The two stderr line prefixes of the contract.
const (
	trapLinePrefix  = "error: "
	abortLinePrefix = "abort: "
)

// abortClassByCode is the exit class of an explicit abort whose reason opens
// with a registered fault code (`ERRnnn`, the shape of an unhandled
// compiler-managed fault). Any other reason is the program's own abort.
var abortClassByCode = map[string]int{
	"ERR001": 66, // NotFound: EX_NOINPUT
	"ERR002": 77, // Permission: EX_NOPERM
	"ERR003": 74, // NotADirectory: EX_IOERR
	"ERR004": 74, // IsADirectory: EX_IOERR
	"ERR005": 70, // InvalidArgument: EX_SOFTWARE
	"ERR006": 73, // AlreadyExists: EX_CANTCREAT
	"ERR007": 75, // TimedOut: EX_TEMPFAIL
	"ERR008": 69, // ConnectionRefused: EX_UNAVAILABLE
	"ERR009": 74, // ConnectionReset: EX_IOERR
	"ERR010": 73, // AddrInUse: EX_CANTCREAT
	"ERR011": 74, // Io: EX_IOERR
	"ERR012": 74, // Closed: EX_IOERR
	"ERR013": 70, // Unset: EX_SOFTWARE
	"ERR014": 69, // Unavailable: EX_UNAVAILABLE
	"ERR015": 75, // Cancelled: EX_TEMPFAIL
}

// abortExitClass is the class an explicit abort exits with: the class of its
// leading fault code when the reason opens with a registered one, otherwise
// the program-logic class. Only the first whitespace-delimited word is
// examined.
func abortExitClass(reason string) int {
	code, _, _ := strings.Cut(reason, " ")
	if class, ok := abortClassByCode[code]; ok {
		return class
	}
	return ExitProgramLogic
}

// FaberTrap is the panic value of a Faber-raised failure. Generated code
// panics with one, constructed through TrapFail, TrapFailWith or TrapAbort;
// generated `main` defers TrapHandle, which is the only recoverer of this
// type. A native panic value is never a FaberTrap, so native failures stay
// native.
type FaberTrap struct {
	// Text is the failure text after the line prefix.
	Text string
	// Abort reports the explicit program abort (`abort: ` line) instead of
	// the trap line (`error: `).
	Abort bool
	// Class is the sysexits exit status the failure exits with.
	Class int
}

// String is the contract's whole stderr line for the failure.
func (t FaberTrap) String() string {
	if t.Abort {
		return abortLinePrefix + t.Text
	}
	return trapLinePrefix + t.Text
}

// TrapFail is the panic value of a Faber-raised failure in the program-logic
// class: the trap line and exit status 70 once TrapHandle is deferred.
// Generated code raises it with the Go `panic` builtin (`panic` is a
// terminating statement in Go's analysis, a helper call is not):
//
//	panic(rt.TrapFail("map missing key"))
func TrapFail(text string) FaberTrap {
	return TrapFailWith(ExitProgramLogic, text)
}

// TrapFailWith is the panic value of a Faber-raised failure in an explicit
// exit class (a failed conversion passes ExitConversion).
func TrapFailWith(class int, text string) FaberTrap {
	return FaberTrap{Text: text, Class: class}
}

// TrapFailUnhandled preserves the class selected by an unhandled fault payload.
func TrapFailUnhandled(text string) FaberTrap {
	return TrapFailWith(abortExitClass(text), text)
}

// TrapAbort is the panic value of the explicit program abort (`mori`, a
// failed `adfirma`): the abort line,
// and the exit class the reason selects.
func TrapAbort(reason string) FaberTrap {
	return FaberTrap{Text: reason, Abort: true, Class: abortExitClass(reason)}
}

// trapExit ends the process; a seam for tests.
var trapExit = os.Exit

// trapErr carries the trap line; a seam for tests.
var trapErr io.Writer = os.Stderr

// TrapHandle ends the process on a Faber-raised failure, per the contract:
// the one stderr line, then the failure's exit class. Generated `main`
// defers it first:
//
//	defer rt.TrapHandle()
//
// A panic Faber did not raise is re-panicked untouched, so a Go runtime
// failure keeps its own stderr and exit status.
func TrapHandle() {
	recovered := recover()
	if recovered == nil {
		return
	}
	trap, ok := recovered.(FaberTrap)
	if !ok {
		panic(recovered)
	}
	fmt.Fprintln(trapErr, trap.String())
	trapExit(trap.Class)
}
