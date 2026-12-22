package rt

import (
	"math"
	"syscall"
	"time"
)

// Go port of the shared clock leaf (crates/faber-leaf/src/clock.rs): the
// four `tempus:*` routes. `nunc` is wall time in nanoseconds since the Unix
// epoch, `monotonicum` is Go's monotonic reading in nanoseconds since the
// package-init epoch, `activum` is process CPU time in nanoseconds (zero on
// a host without that clock), and `dormiet` sleeps for a millisecond count.
// Civil datetime stays pure Faber.

// leafClockEpoch is the monotonic origin, taken once at package init, the
// Go twin of the Rust leaf's MONOTONIC_ORIGIN.
var leafClockEpoch = time.Now()

// leafClockNeverCancelled is handed to the registered `tempus:dormiet`
// handler: the leaf bridge carries no cancellation channel yet, so a
// registered sleep waits out the full delay. Tests reach cancellation
// through leafSleepWithCancel instead.
var leafClockNeverCancelled = make(chan struct{})

// leafSleep waits for d and reports true, or reports false when cancelled
// closes first. The bridge handler signature has no cancellation channel,
// so the handler below reaches this through the package variable while
// tests call it directly.
var leafSleep = func(d time.Duration, cancelled <-chan struct{}) bool {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
		return true
	case <-cancelled:
		return false
	}
}

// leafSleepWithCancel exposes the cancellable wait tests drive directly.
func leafSleepWithCancel(d time.Duration, cancelled <-chan struct{}) bool {
	return leafSleep(d, cancelled)
}

func init() {
	registerLeaf("tempus:nunc", leafClockNow)
	registerLeaf("tempus:monotonicum", leafClockMonotonic)
	registerLeaf("tempus:activum", leafClockActive)
	registerLeaf("tempus:dormiet", leafClockSleep)
}

// leafClockNoArgs enforces the empty argument list of `nunc`,
// `monotonicum` and `activum`.
func leafClockNoArgs(args []interface{}) *LeafError {
	if len(args) != 0 {
		return leafError(LeafKindInvalidArgument, "")
	}
	return nil
}

// leafClockNow answers `tempus:nunc`: wall time in nanoseconds since the
// Unix epoch.
func leafClockNow(args []interface{}) (interface{}, *LeafError) {
	if fault := leafClockNoArgs(args); fault != nil {
		return nil, fault
	}
	return time.Now().UnixNano(), nil
}

// leafClockMonotonic answers `tempus:monotonicum`: nanoseconds of Go's
// monotonic reading since the package-init epoch.
func leafClockMonotonic(args []interface{}) (interface{}, *LeafError) {
	if fault := leafClockNoArgs(args); fault != nil {
		return nil, fault
	}
	return int64(time.Since(leafClockEpoch)), nil
}

// leafClockActive answers `tempus:activum`: process CPU time in nanoseconds,
// zero on a host where the reading fails.
func leafClockActive(args []interface{}) (interface{}, *LeafError) {
	if fault := leafClockNoArgs(args); fault != nil {
		return nil, fault
	}
	return leafClockProcessCPUNanos(), nil
}

// leafClockProcessCPUNanos sums the process's user and system CPU time
// (RUSAGE_SELF), the Go twin of the Rust leaf's
// CLOCK_PROCESS_CPUTIME_ID. A failing read is 0; wall-clock time is never a
// substitute.
func leafClockProcessCPUNanos() int64 {
	var usage syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &usage); err != nil {
		return 0
	}
	return leafClockTimevalNanos(usage.Utime) + leafClockTimevalNanos(usage.Stime)
}

// leafClockTimevalNanos widens one timeval to nanoseconds; the fields are
// 32-bit on some hosts, so the conversion is real there.
func leafClockTimevalNanos(tv syscall.Timeval) int64 {
	return int64(tv.Sec)*1_000_000_000 + int64(tv.Usec)*1_000
}

// leafClockSleep answers `tempus:dormiet`: sleep for a non-negative
// millisecond count, unit on completion. Until the bridge carries a
// cancellation channel the wait is uncancellable.
func leafClockSleep(args []interface{}) (interface{}, *LeafError) {
	ms, fault := leafArgInt("tempus:dormiet", args, 0)
	if fault != nil {
		return nil, fault
	}
	if ms < 0 {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	if ms == 0 {
		return nil, nil
	}
	leafSleep(leafClockDuration(ms), leafClockNeverCancelled)
	return nil, nil
}

// leafClockDuration converts a millisecond count to a Duration, saturating
// at the largest representable duration like the Rust leaf's saturating
// conversion.
func leafClockDuration(ms int64) time.Duration {
	if ms > int64(math.MaxInt64)/int64(time.Millisecond) {
		return time.Duration(math.MaxInt64)
	}
	return time.Duration(ms) * time.Millisecond
}
