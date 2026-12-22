package rt

import (
	"bytes"
	"testing"
)

// defer TrapHandle inside a helper whose own deferred capture sees what the
// handler re-panics, so the pass-through path runs as it does in a program.
func repanicThrough(recovered any) (recaptured any) {
	defer func() { recaptured = recover() }()
	defer TrapHandle()
	panic(recovered)
}

func TestTrapFailIsTheContractLineAndClass(t *testing.T) {
	trap := TrapFail("map missing key")
	if trap.Text != "map missing key" || trap.Abort {
		t.Fatalf("trap = %+v, want the trap line text", trap)
	}
	if trap.Class != ExitProgramLogic {
		t.Fatalf("class = %d, want %d", trap.Class, ExitProgramLogic)
	}
	if got, want := trap.String(), "error: map missing key"; got != want {
		t.Fatalf("line = %q, want %q", got, want)
	}
}

func TestTrapFailWithCarriesTheExplicitClass(t *testing.T) {
	trap := TrapFailWith(ExitConversion, "value to integer conversion failed")
	if trap.Class != ExitConversion {
		t.Fatalf("class = %d, want %d", trap.Class, ExitConversion)
	}
}

func TestTrapAbortIsTheAbortLine(t *testing.T) {
	trap := TrapAbort("boom")
	if !trap.Abort {
		t.Fatal("trap is not an abort")
	}
	if trap.Class != ExitProgramLogic {
		t.Fatalf("class = %d, want %d", trap.Class, ExitProgramLogic)
	}
	if got, want := trap.String(), "abort: boom"; got != want {
		t.Fatalf("line = %q, want %q", got, want)
	}
}

func TestAbortExitClass(t *testing.T) {
	cases := []struct {
		reason string
		want   int
	}{
		{"boom", ExitProgramLogic},
		{"ERR001 file not found", 66},
		{"ERR002 no permission", 77},
		{"ERR007 timed out", 75},
		{"ERR015 cancelled", 75},
		{"ERR999 unregistered", ExitProgramLogic},
		{"mentions ERR001 later", ExitProgramLogic},
	}
	for _, want := range cases {
		if got := abortExitClass(want.reason); got != want.want {
			t.Fatalf("abortExitClass(%q) = %d, want %d", want.reason, got, want.want)
		}
	}
}

func TestTrapHandleEndsTheProcessOnAFaberTrap(t *testing.T) {
	previousExit, previousErr := trapExit, trapErr
	defer func() { trapExit, trapErr = previousExit, previousErr }()
	var line bytes.Buffer
	exited := -1
	trapErr = &line
	trapExit = func(code int) { exited = code }

	func() {
		defer TrapHandle()
		panic(TrapFail("list index trap"))
	}()

	if exited != ExitProgramLogic {
		t.Fatalf("exit status = %d, want %d", exited, ExitProgramLogic)
	}
	if got, want := line.String(), "error: list index trap\n"; got != want {
		t.Fatalf("stderr = %q, want %q", got, want)
	}
}

func TestTrapHandlePassesANativePanicThrough(t *testing.T) {
	previousExit, previousErr := trapExit, trapErr
	defer func() { trapExit, trapErr = previousExit, previousErr }()
	var line bytes.Buffer
	trapErr = &line
	trapExit = func(int) { t.Fatal("a native panic must not exit through the trap handler") }

	recaptured := repanicThrough("native runtime failure")
	if recaptured != "native runtime failure" {
		t.Fatalf("recaptured %v, want the native panic value", recaptured)
	}
	if line.Len() != 0 {
		t.Fatalf("stderr = %q, want nothing written", line.String())
	}
}

func TestTrapHandleReturnsOnNoPanic(t *testing.T) {
	previousExit, previousErr := trapExit, trapErr
	defer func() { trapExit, trapErr = previousExit, previousErr }()
	var line bytes.Buffer
	trapErr = &line
	trapExit = func(int) { t.Fatal("no panic must not exit") }

	TrapHandle()
	if line.Len() != 0 {
		t.Fatalf("stderr = %q, want nothing written", line.String())
	}
}

func TestTrapFailUnhandled(t *testing.T) {
	for _, tc := range []struct {
		text  string
		class int
	}{
		{"ERR001 file not found", 66}, {"plain failure", 70}, {"ERR999 unknown", 70},
	} {
		trap := TrapFailUnhandled(tc.text)
		if trap.Abort || trap.Class != tc.class || trap.String() != "error: "+tc.text {
			t.Fatalf("TrapFailUnhandled(%q) = %+v, line %q", tc.text, trap, trap.String())
		}
	}
}
