package rt

import (
	"bytes"
	"testing"
)

// installStdioWriters swaps the package sinks for buffers for one test and
// restores them on cleanup, so the write routes never touch the test
// process's real standard streams.
func installStdioWriters(t *testing.T) (*bytes.Buffer, *bytes.Buffer) {
	t.Helper()
	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	previousOut, previousErr := leafStdout, leafStderr
	t.Cleanup(func() {
		leafStdout = previousOut
		leafStderr = previousErr
	})
	leafStdout = stdout
	leafStderr = stderr
	return stdout, stderr
}

// TestLeafStdioWriteRegisteredRoutes pins that every sync/async write route is
// in the leaf registry.
func TestLeafStdioWriteRegisteredRoutes(t *testing.T) {
	for _, route := range []string{
		"consolum:funde",
		"consolum:dic", "consolum:dicet",
		"consolum:mone", "consolum:monet",
	} {
		if leafRoutes[route] == nil {
			t.Fatalf("leaf route %q is not registered", route)
		}
	}
}

// TestLeafStdioWriteStdout pins `consolum:dic` (msg with no newline).
func TestLeafStdioWriteStdout(t *testing.T) {
	stdout, _ := installStdioWriters(t)

	value, fault := leafRoutes["consolum:dic"]([]interface{}{"a"})
	if value != nil || fault != nil {
		t.Fatalf("consolum:dic = (%#v, %v), want unit", value, fault)
	}
	if got := stdout.String(); got != "a" {
		t.Fatalf("consolum:dic wrote %q, want %q", got, "a")
	}
}

// TestLeafStdioWriteStderr pins `consolum:mone`: msg with no newline on
// standard error.
func TestLeafStdioWriteStderr(t *testing.T) {
	_, stderr := installStdioWriters(t)
	value, fault := leafRoutes["consolum:mone"]([]interface{}{"w"})
	if value != nil || fault != nil {
		t.Fatalf("consolum:mone = (%#v, %v), want unit", value, fault)
	}
	if got := stderr.String(); got != "w" {
		t.Fatalf("consolum:mone wrote %q, want %q", got, "w")
	}
}

// TestLeafStdioWriteBytes pins `consolum:funde` for both payload shapes: a
// single []byte and one integer per byte.
func TestLeafStdioWriteBytes(t *testing.T) {
	stdout, _ := installStdioWriters(t)

	value, fault := leafRoutes["consolum:funde"]([]interface{}{[]byte{104, 105}})
	if value != nil || fault != nil {
		t.Fatalf("consolum:funde bytes = (%#v, %v), want unit", value, fault)
	}
	if got := stdout.String(); got != "hi" {
		t.Fatalf("consolum:funde bytes wrote %q, want %q", got, "hi")
	}

	stdout.Reset()
	value, fault = leafRoutes["consolum:funde"]([]interface{}{int64(104), int64(105)})
	if value != nil || fault != nil {
		t.Fatalf("consolum:funde ints = (%#v, %v), want unit", value, fault)
	}
	if got := stdout.String(); got != "hi" {
		t.Fatalf("consolum:funde ints wrote %q, want %q", got, "hi")
	}
}

// TestLeafStdioWriteBytesRejectsInvalidData pins that `consolum:funde` rejects
// a byte outside 0..=255, a non-integer payload, and an empty payload with
// InvalidArgument and an empty path, the Rust leaf's rule.
func TestLeafStdioWriteBytesRejectsInvalidData(t *testing.T) {
	installStdioWriters(t)
	for _, args := range [][]interface{}{
		{int64(300)},
		{int64(-1)},
		{"nope"},
		nil,
	} {
		value, fault := leafRoutes["consolum:funde"](args)
		if value != nil {
			t.Fatalf("consolum:funde(%#v) = %#v, want a fault", args, value)
		}
		if fault == nil || fault.Kind != LeafKindInvalidArgument {
			t.Fatalf("consolum:funde(%#v) fault = %v, want InvalidArgument", args, fault)
		}
		if fault.Path != "" {
			t.Fatalf("consolum:funde(%#v) path = %q, want empty", args, fault.Path)
		}
	}
}

// TestLeafStdioWriteAsyncTwinsMatch pins that each async twin writes exactly
// the bytes of its sync twin.
func TestLeafStdioWriteAsyncTwinsMatch(t *testing.T) {
	pairs := []struct {
		sync  string
		async string
	}{
		{"consolum:dic", "consolum:dicet"},
		{"consolum:mone", "consolum:monet"},
	}
	for _, pair := range pairs {
		stdout, stderr := installStdioWriters(t)
		if _, fault := leafRoutes[pair.sync]([]interface{}{"x"}); fault != nil {
			t.Fatalf("%s fault = %v", pair.sync, fault)
		}
		syncOut, syncErr := stdout.String(), stderr.String()
		stdout.Reset()
		stderr.Reset()
		if _, fault := leafRoutes[pair.async]([]interface{}{"x"}); fault != nil {
			t.Fatalf("%s fault = %v", pair.async, fault)
		}
		if stdout.String() != syncOut || stderr.String() != syncErr {
			t.Fatalf("%s wrote (%q, %q), %s wrote (%q, %q)",
				pair.sync, syncOut, syncErr, pair.async, stdout.String(), stderr.String())
		}
	}
}
