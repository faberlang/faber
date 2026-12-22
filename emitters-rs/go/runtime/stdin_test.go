// Stdin regression tests for content, EOF, and shared buffering.
package rt

import (
	"bufio"
	"errors"
	"io"
	"strings"
	"testing"
)

func TestSermoReadLineSharesOneReader(t *testing.T) {
	saved := stdinReader
	defer func() { stdinReader = saved }()
	stdinReader = bufio.NewReader(strings.NewReader("a\r\nb\nc"))
	for _, want := range []string{"a", "b", "c"} {
		got := SermoReadLine()
		if got == nil || *got != want {
			t.Fatalf("got %v, want %q", got, want)
		}
	}
	if got := SermoReadLine(); got != nil {
		t.Fatalf("end of input: got %q, want nil", *got)
	}
}

func TestSermoReadAllPreservesInput(t *testing.T) {
	for _, tc := range []struct {
		name  string
		input string
	}{
		{"empty", ""},
		{"lines", "one\ntwo\n"},
		{"blank_lines", "\n\n"},
		{"unicode_and_crlf", "café\r\n  終\r\n"},
		{"unterminated", "last line"},
		{"whitespace", " \t\r\n \t"},
		{"larger_than_buffer", strings.Repeat("line\n", 4096)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			installStdin(t, tc.input)
			got := SermoReadAll()
			if tc.input == "" {
				if got != nil {
					t.Fatalf("empty input: got %q, want nil", *got)
				}
			} else if got == nil || *got != tc.input {
				t.Fatalf("got %v, want %q", got, tc.input)
			}
			if got := SermoReadAll(); got != nil {
				t.Fatalf("second read: got %q, want nil", *got)
			}
			if got := SermoReadLine(); got != nil {
				t.Fatalf("line after read-all: got %q, want nil", *got)
			}
		})
	}
}

func TestSermoReadAllUsesBufferedRemainder(t *testing.T) {
	for _, tc := range []struct {
		name  string
		first string
		rest  string
	}{
		{"lines", "one", "two\nthree\n"},
		{"blank_then_unicode", "", "終\r\n"},
		{"unterminated_remainder", "first", "last"},
		{"larger_than_buffer", "first", strings.Repeat("line\n", 4096)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			installStdin(t, tc.first+"\r\n"+tc.rest)
			if got := SermoReadLine(); got == nil || *got != tc.first {
				t.Fatalf("first line: got %v, want %q", got, tc.first)
			}
			// Exercise read-ahead explicitly: bypassing stdinReader would lose
			// these bytes even though they are no longer in the underlying input.
			if stdinReader.Buffered() == 0 {
				t.Fatal("line read must leave buffered input for this regression")
			}
			if got := SermoReadAll(); got == nil || *got != tc.rest {
				t.Fatalf("remainder: got %v, want %q", got, tc.rest)
			}
			if got := SermoReadLine(); got != nil {
				t.Fatalf("line after read-all: got %q, want nil", *got)
			}
			if got := SermoReadAll(); got != nil {
				t.Fatalf("read-all after EOF: got %q, want nil", *got)
			}
		})
	}
}

func TestSermoReadAllAfterUnterminatedLine(t *testing.T) {
	installStdin(t, "last")
	if got := SermoReadLine(); got == nil || *got != "last" {
		t.Fatalf("unterminated line: got %v, want last", got)
	}
	if got := SermoReadAll(); got != nil {
		t.Fatalf("read-all after last line: got %q, want nil", *got)
	}
}

type stdinReadError struct {
	err error
}

func (r stdinReadError) Read([]byte) (int, error) {
	return 0, r.err
}

func TestSermoReadAllTrapsReadErrors(t *testing.T) {
	for _, input := range []string{"", "partial\n"} {
		t.Run(input, func(t *testing.T) {
			installStdin(t, "")
			readErr := errors.New("stdin read failed")
			stdinReader = bufio.NewReader(io.MultiReader(strings.NewReader(input), stdinReadError{readErr}))
			defer func() {
				if got := recover(); got != readErr.Error() {
					t.Fatalf("panic = %v, want %q", got, readErr.Error())
				}
			}()
			SermoReadAll()
		})
	}
}
