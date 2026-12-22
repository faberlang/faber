package rt

import (
	"bufio"
	"bytes"
	"os"
	"os/exec"
	"strings"
	"syscall"
	"testing"
)

// installStdin swaps the shared stdin reader for one test and restores it on
// cleanup, so the test drives the leaf without touching the real standard
// input of the test process.
func installStdin(t *testing.T, input string) {
	t.Helper()
	previous := stdinReader
	t.Cleanup(func() { stdinReader = previous })
	stdinReader = bufio.NewReader(strings.NewReader(input))
}

// TestLeafStdioReadsRegisteredRoutes pins that the read routes and the tty
// predicates are in the leaf registry.
func TestLeafStdioReadsRegisteredRoutes(t *testing.T) {
	for _, route := range []string{
		"consolum:hauri", "consolum:hauriet",
		"consolum:lege", "consolum:leget",
		"consolum:audit", "consolum:loquitur", "consolum:admonet",
		"consolum:desinit",
	} {
		if leafRoutes[route] == nil {
			t.Fatalf("leaf route %q is not registered", route)
		}
	}
}

// TestLeafStdioReadsLine pins `consolum:lege`/`leget`: `\n` is stripped, then
// `\r`, and end of input is the empty string.
func TestLeafStdioReadsLine(t *testing.T) {
	for _, route := range []string{"consolum:lege", "consolum:leget"} {
		installStdin(t, "ab\r\ncd")
		for _, want := range []string{"ab", "cd", ""} {
			value, fault := leafRoutes[route](nil)
			if fault != nil {
				t.Fatalf("%s fault = %v", route, fault)
			}
			got, ok := value.(string)
			if !ok || got != want {
				t.Fatalf("%s = %#v, want %q", route, value, want)
			}
		}
	}
}

// TestLeafStdioReadsBytes pins `consolum:hauri`/`hauriet`: one Read of the
// requested length, and an empty (non-nil) slice for a zero-length request.
func TestLeafStdioReadsBytes(t *testing.T) {
	for _, route := range []string{"consolum:hauri", "consolum:hauriet"} {
		installStdin(t, "xyz")
		value, fault := leafRoutes[route]([]interface{}{int64(2)})
		if fault != nil {
			t.Fatalf("%s fault = %v", route, fault)
		}
		got, ok := value.([]byte)
		if !ok || !bytes.Equal(got, []byte("xy")) {
			t.Fatalf("%s = %#v, want %q", route, value, "xy")
		}
		empty, fault := leafRoutes[route]([]interface{}{int64(0)})
		if fault != nil {
			t.Fatalf("%s zero-length fault = %v", route, fault)
		}
		emptyBytes, ok := empty.([]byte)
		if !ok || emptyBytes == nil || len(emptyBytes) != 0 {
			t.Fatalf("%s zero-length = %#v, want empty []byte", route, empty)
		}
	}
}

// TestLeafStdioReadsBytesRejectsInvalidLength pins both bounds: a negative
// byte_length and one over the shared cap are InvalidArgument.
func TestLeafStdioReadsBytesRejectsInvalidLength(t *testing.T) {
	installStdin(t, "xyz")
	for _, length := range []int64{-1, MAX_STDIN_READ_BYTES + 1} {
		value, fault := leafRoutes["consolum:hauri"]([]interface{}{length})
		if value != nil {
			t.Fatalf("consolum:hauri(%d) = %#v, want a fault", length, value)
		}
		if fault == nil || fault.Kind != LeafKindInvalidArgument {
			t.Fatalf("consolum:hauri(%d) fault = %v, want InvalidArgument", length, fault)
		}
	}
}

// TestLeafStdioReadsRejectsExtraArgs pins the empty argument lists: a line
// read or a tty predicate with any argument is InvalidArgument.
func TestLeafStdioReadsRejectsExtraArgs(t *testing.T) {
	installStdin(t, "ab")
	for _, route := range []string{
		"consolum:lege", "consolum:leget",
		"consolum:audit", "consolum:loquitur", "consolum:admonet",
	} {
		value, fault := leafRoutes[route]([]interface{}{int64(1)})
		if value != nil {
			t.Fatalf("%s extra-arg = %#v, want a fault", route, value)
		}
		if fault == nil || fault.Kind != LeafKindInvalidArgument {
			t.Fatalf("%s extra-arg fault = %v, want InvalidArgument", route, fault)
		}
	}
}

// TestLeafStdioReadsTTYPredicates pins `audit`/`loquitur`/`admonet` as bool
// replies with no fault on the process's streams.
func TestLeafStdioReadsTTYPredicates(t *testing.T) {
	for _, route := range []string{"consolum:audit", "consolum:loquitur", "consolum:admonet"} {
		value, fault := leafRoutes[route](nil)
		if fault != nil {
			t.Fatalf("%s fault = %v", route, fault)
		}
		if _, ok := value.(bool); !ok {
			t.Fatalf("%s = %#v, want bool", route, value)
		}
	}
}

// TestLeafStdioRegistersEverySharedRoute pins the whole shared stdio route
// surface (crates/faber-leaf/src/stdio.rs ROUTES). The Go target declares the
// entire Stdio leaf, so a missing route is a declaration-honesty defect, not a
// deferred feature: this list grows with the Rust leaf.
func TestLeafStdioRegistersEverySharedRoute(t *testing.T) {
	for _, route := range []string{
		"consolum:hauri", "consolum:hauriet",
		"consolum:lege", "consolum:leget",
		"consolum:funde",
		"consolum:dic", "consolum:dicet",
		"consolum:mone", "consolum:monet",
		"consolum:audit", "consolum:loquitur", "consolum:admonet",
		"consolum:desinit",
		"consolum:metire",
		"consolum:raw", "consolum:key",
	} {
		if leafRoutes[route] == nil {
			t.Fatalf("leaf route %q is not registered", route)
		}
	}
}

// TestLeafStdioSizeDegenerateWithoutTty pins `consolum:metire`: under `go
// test` standard output is not a terminal, so the route answers the degenerate
// [0, 0] rather than faulting, and any argument is InvalidArgument.
func TestLeafStdioSizeDegenerateWithoutTty(t *testing.T) {
	value, fault := leafRoutes["consolum:metire"]([]interface{}{int64(1)})
	if value != nil {
		t.Fatalf("consolum:metire extra-arg = %#v, want a fault", value)
	}
	if fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("consolum:metire extra-arg fault = %v, want InvalidArgument", fault)
	}
	if isTerminal(os.Stdout) {
		t.Skip("standard output is a terminal; the degenerate size is not observable")
	}
	for _, args := range [][]interface{}{nil, {}} {
		value, fault := leafRoutes["consolum:metire"](args)
		if fault != nil {
			t.Fatalf("consolum:metire fault = %v", fault)
		}
		size, ok := value.([]interface{})
		if !ok || len(size) != 2 {
			t.Fatalf("consolum:metire = %#v, want a two-int list", value)
		}
		for i, want := range []int64{0, 0} {
			got, ok := size[i].(int64)
			if !ok || got != want {
				t.Fatalf("consolum:metire[%d] = %#v, want %d", i, size[i], want)
			}
		}
	}
}

func TestLeafStdioNonTTYRawAndKey(t *testing.T) {
	if isTerminal(os.Stdin) {
		t.Skip("standard input is a terminal")
	}
	for _, on := range []bool{true, false} {
		value, fault := leafRoutes["consolum:raw"]([]interface{}{on})
		if fault != nil || value != nil {
			t.Fatalf("raw(%v) = %#v, %v; want successful no-op", on, value, fault)
		}
	}
	value, fault := leafRoutes["consolum:key"](nil)
	if fault != nil || value != nil {
		t.Fatalf("key on non-terminal stdin = %#v, %v; want none", value, fault)
	}
	if _, fault := leafRoutes["consolum:raw"]([]interface{}{true, false}); fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("raw with extra argument fault = %v, want InvalidArgument", fault)
	}
	if _, fault := leafRoutes["consolum:key"]([]interface{}{int64(1)}); fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("key with extra argument fault = %v, want InvalidArgument", fault)
	}
}

// runStdinFileTest gives the child a real fd 0 without changing the test
// runner's descriptors or relying on its stdin being a particular device.
func runStdinFileTest(t *testing.T, input *os.File, kind string) {
	t.Helper()
	name := strings.Split(t.Name(), "/")[0]
	cmd := exec.Command(os.Args[0], "-test.run=^"+name+"$", "-test.timeout=10s")
	cmd.Stdin = input
	cmd.Env = append(os.Environ(), "FABER_STDIO_INPUT_TEST="+kind)
	if output, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("stdin %s: %v\n%s", kind, err, output)
	}
}

func TestLeafStdioNonTTYRawAndKeyExplicitInput(t *testing.T) {
	if name := os.Getenv("FABER_STDIO_INPUT_TEST"); name != "" {
		if value, fault := leafRoutes["consolum:audit"](nil); value != false || fault != nil {
			t.Fatalf("stdin_is_tty = %#v, %v; want false", value, fault)
		}
		for _, on := range []bool{true, true, false, false} {
			value, fault := leafRoutes["consolum:raw"]([]interface{}{on})
			if value != nil || fault != nil {
				t.Fatalf("raw(%v) = %#v, %v; want successful no-op", on, value, fault)
			}
			if leafStdioRawOriginal != nil {
				t.Fatal("non-terminal raw mode saved terminal state")
			}
		}
		RestoreTTYMode()
		value, fault := leafRoutes["consolum:key"](nil)
		if value != nil || fault != nil {
			t.Fatalf("key = %#v, %v; want none", value, fault)
		}
		if name == "pipe" {
			var one [1]byte
			if n, err := os.Stdin.Read(one[:]); err != nil || n != 1 || one[0] != 'x' {
				t.Fatalf("key consumed pipe input: read = %d, %v, %q", n, err, one[:])
			}
		}
		return
	}
	for _, name := range []string{"dev-null", "pipe"} {
		t.Run(name, func(t *testing.T) {
			var input *os.File
			var err error
			if name == "dev-null" {
				input, err = os.Open(os.DevNull)
			} else {
				var writer *os.File
				input, writer, err = os.Pipe()
				if err == nil {
					defer writer.Close()
					if _, err = writer.Write([]byte("x")); err != nil {
						t.Fatal(err)
					}
				}
			}
			if err != nil {
				t.Fatal(err)
			}
			defer input.Close()
			runStdinFileTest(t, input, name)
		})
	}
}

func TestLeafStdioRawModeRejectsClosedInput(t *testing.T) {
	if os.Getenv("FABER_STDIO_INPUT_TEST") != "closed" {
		input, err := os.Open(os.DevNull)
		if err != nil {
			t.Fatal(err)
		}
		defer input.Close()
		runStdinFileTest(t, input, "closed")
		return
	}
	if err := syscall.Close(0); err != nil {
		t.Fatal(err)
	}
	if fault := leafStdioSetRawMode(true); fault == nil || fault.Kind != LeafKindIo {
		t.Fatalf("raw mode on a closed descriptor fault = %v, want Io", fault)
	}
	if leafStdioRawOriginal != nil {
		t.Fatal("failed raw mode saved terminal state")
	}
}

// TestLeafStdioEndedProbesWithoutConsuming pins `consolum:desinit`: false while
// input remains (and the next line read still sees it), true at end of input,
// InvalidArgument for any argument.
func TestLeafStdioEndedProbesWithoutConsuming(t *testing.T) {
	installStdin(t, "ab\n")
	value, fault := leafRoutes["consolum:desinit"](nil)
	if fault != nil || value != false {
		t.Fatalf("desinit with input = %#v, %v", value, fault)
	}
	line, _ := leafRoutes["consolum:lege"](nil)
	if line != "ab" {
		t.Fatalf("line after probe = %#v", line)
	}
	value, fault = leafRoutes["consolum:desinit"](nil)
	if fault != nil || value != true {
		t.Fatalf("desinit at end = %#v, %v", value, fault)
	}
	if _, fault := leafRoutes["consolum:desinit"]([]interface{}{int64(1)}); fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("desinit with an argument = %v", fault)
	}
}
