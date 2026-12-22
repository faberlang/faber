package rt

import (
	"testing"
	"time"
)

// leafClockInt reads one registered no-argument clock route and insists on
// the int64 reply shape.
func leafClockInt(t *testing.T, route string) int64 {
	t.Helper()
	value, fault := leafRoutes[route](nil)
	if fault != nil {
		t.Fatalf("%s fault = %v", route, fault)
	}
	got, ok := value.(int64)
	if !ok {
		t.Fatalf("%s = %#v, want int64", route, value)
	}
	return got
}

// TestLeafClockRegisteredRoutes pins the four `tempus:*` routes in the leaf
// registry.
func TestLeafClockRegisteredRoutes(t *testing.T) {
	for _, route := range []string{
		"tempus:nunc", "tempus:monotonicum",
		"tempus:activum", "tempus:dormiet",
	} {
		if leafRoutes[route] == nil {
			t.Fatalf("leaf route %q is not registered", route)
		}
	}
}

// TestLeafClockNowIsWallClock pins `tempus:nunc` as wall time in nanoseconds
// since the Unix epoch, within one second of the test's own clock.
func TestLeafClockNowIsWallClock(t *testing.T) {
	got := leafClockInt(t, "tempus:nunc")
	now := time.Now().UnixNano()
	if got < now-int64(time.Second) || got > now+int64(time.Second) {
		t.Fatalf("tempus:nunc = %d, want within one second of %d", got, now)
	}
}

// TestLeafClockMonotonicNonDecreasing pins `tempus:monotonicum` as a
// non-decreasing monotonic reading.
func TestLeafClockMonotonicNonDecreasing(t *testing.T) {
	first := leafClockInt(t, "tempus:monotonicum")
	second := leafClockInt(t, "tempus:monotonicum")
	if second < first {
		t.Fatalf("tempus:monotonicum went backwards: %d then %d", first, second)
	}
}

// TestLeafClockActiveNonNegative pins `tempus:activum` as an int64 process
// CPU reading that never goes negative.
func TestLeafClockActiveNonNegative(t *testing.T) {
	if got := leafClockInt(t, "tempus:activum"); got < 0 {
		t.Fatalf("tempus:activum = %d, want non-negative", got)
	}
}

// TestLeafClockSleepWaitsAtLeast pins `tempus:dormiet` as a wait of at
// least the requested millisecond count, answering unit.
func TestLeafClockSleepWaitsAtLeast(t *testing.T) {
	start := time.Now()
	value, fault := leafRoutes["tempus:dormiet"]([]interface{}{int64(10)})
	if fault != nil {
		t.Fatalf("tempus:dormiet fault = %v", fault)
	}
	if value != nil {
		t.Fatalf("tempus:dormiet = %#v, want unit", value)
	}
	if elapsed := time.Since(start); elapsed < 10*time.Millisecond {
		t.Fatalf("tempus:dormiet(10) returned after %v, want at least 10ms", elapsed)
	}
}

// TestLeafClockSleepZeroReturnsUnit pins the zero-millisecond short circuit.
func TestLeafClockSleepZeroReturnsUnit(t *testing.T) {
	value, fault := leafRoutes["tempus:dormiet"]([]interface{}{int64(0)})
	if fault != nil {
		t.Fatalf("tempus:dormiet(0) fault = %v", fault)
	}
	if value != nil {
		t.Fatalf("tempus:dormiet(0) = %#v, want unit", value)
	}
}

// TestLeafClockSleepRejectsNegative pins a negative millisecond count as
// InvalidArgument.
func TestLeafClockSleepRejectsNegative(t *testing.T) {
	value, fault := leafRoutes["tempus:dormiet"]([]interface{}{int64(-1)})
	if value != nil {
		t.Fatalf("tempus:dormiet(-1) = %#v, want a fault", value)
	}
	if fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("tempus:dormiet(-1) fault = %v, want InvalidArgument", fault)
	}
}

// TestLeafClockSleepCancelledPromptly pins leafSleepWithCancel as a wait
// that abandons a long sleep when the cancellation channel is closed.
func TestLeafClockSleepCancelledPromptly(t *testing.T) {
	cancelled := make(chan struct{})
	close(cancelled)
	start := time.Now()
	if leafSleepWithCancel(time.Hour, cancelled) {
		t.Fatalf("leafSleepWithCancel reported completion, want cancelled")
	}
	if elapsed := time.Since(start); elapsed >= time.Second {
		t.Fatalf("leafSleepWithCancel returned after %v, want under 1s", elapsed)
	}
}
