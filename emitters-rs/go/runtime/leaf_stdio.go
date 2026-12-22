package rt

import (
	"io"
	"os"
	"strings"
	"sync"
	"syscall"
	"unsafe"
)

// Go port of the read half of the shared stdio leaf
// (crates/faber-leaf/src/stdio.rs): `consolum:hauri`/`hauriet`,
// `consolum:lege`/`leget`, the three tty predicates, the non-consuming
// end-of-input probe `consolum:desinit`, terminal size `consolum:metire`, and the
// non-blocking raw/key controls `consolum:raw`/`consolum:key`. The write routes live in
// leaf_stdio_write.go.
//
// Reads share `stdinReader` (stdin.go) so a byte read and a line read see one
// stream: a second reader would drop the bytes the first one buffered ahead.

// MAX_STDIN_READ_BYTES is the cap on one `consolum:hauri` read, matching the
// Rust leaf's constant.
const MAX_STDIN_READ_BYTES int64 = 1024 * 1024

func init() {
	registerLeaf("consolum:hauri", leafStdioReadBytes)
	registerLeaf("consolum:hauriet", leafStdioReadBytes)
	registerLeaf("consolum:lege", leafStdioReadLine)
	registerLeaf("consolum:leget", leafStdioReadLine)
	registerLeaf("consolum:audit", leafStdioStdinIsTTY)
	registerLeaf("consolum:loquitur", leafStdioStdoutIsTTY)
	registerLeaf("consolum:admonet", leafStdioStderrIsTTY)
	registerLeaf("consolum:desinit", leafStdioEnded)
	registerLeaf("consolum:metire", leafStdioSize)
	registerLeaf("consolum:raw", leafStdioRaw)
	registerLeaf("consolum:key", leafStdioKey)
}

// leafStdioEnded answers `consolum:desinit`: blocks until a byte arrives or
// the stream closes, then reports whether stdin has no more bytes. Peek
// consumes nothing, so a following line read still sees the pending input.
func leafStdioEnded(args []interface{}) (interface{}, *LeafError) {
	if fault := leafStdioNoArgs(args); fault != nil {
		return nil, fault
	}
	_, err := stdinReader.Peek(1)
	if err == io.EOF {
		return true, nil
	}
	if err != nil {
		return nil, leafErrorFromOS(err, "")
	}
	return false, nil
}

// leafStdioNoArgs enforces the empty argument list of the line reads and the
// tty predicates; any argument is InvalidArgument.
func leafStdioNoArgs(args []interface{}) *LeafError {
	if len(args) != 0 {
		return leafError(LeafKindInvalidArgument, "")
	}
	return nil
}

// leafStdioReadBytes answers `consolum:hauri`/`hauriet`: one Read of at most
// byte_length bytes from the shared stdin reader. End of input is a short
// read, not a fault; a zero-length request reads nothing.
func leafStdioReadBytes(args []interface{}) (interface{}, *LeafError) {
	length, fault := leafArgInt("consolum:hauri", args, 0)
	if fault != nil {
		return nil, fault
	}
	if length < 0 || length > MAX_STDIN_READ_BYTES {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	if length == 0 {
		return []byte{}, nil
	}
	buf := make([]byte, int(length))
	read, err := stdinReader.Read(buf)
	if err != nil && err != io.EOF {
		return nil, leafErrorFromOS(err, "")
	}
	return buf[:read], nil
}

// leafStdioReadLine answers `consolum:lege`/`leget`: one line without its
// terminator, stripping one trailing `\n` and then one trailing `\r`. At end
// of input it returns the empty string, the Rust leaf's rule.
func leafStdioReadLine(args []interface{}) (interface{}, *LeafError) {
	if fault := leafStdioNoArgs(args); fault != nil {
		return nil, fault
	}
	line, err := stdinReader.ReadString('\n')
	if line == "" && err != nil {
		if err == io.EOF {
			return "", nil
		}
		return nil, leafErrorFromOS(err, "")
	}
	line = strings.TrimSuffix(line, "\n")
	line = strings.TrimSuffix(line, "\r")
	return line, nil
}

// leafStdioStdinIsTTY answers `consolum:audit`.
func leafStdioStdinIsTTY(args []interface{}) (interface{}, *LeafError) {
	return leafStdioIsTerminal(os.Stdin, args)
}

// leafStdioStdoutIsTTY answers `consolum:loquitur`.
func leafStdioStdoutIsTTY(args []interface{}) (interface{}, *LeafError) {
	return leafStdioIsTerminal(os.Stdout, args)
}

// leafStdioStderrIsTTY answers `consolum:admonet`.
func leafStdioStderrIsTTY(args []interface{}) (interface{}, *LeafError) {
	return leafStdioIsTerminal(os.Stderr, args)
}

// leafStdioIsTerminal answers whether f is a terminal.
func leafStdioIsTerminal(f *os.File, args []interface{}) (interface{}, *LeafError) {
	if fault := leafStdioNoArgs(args); fault != nil {
		return nil, fault
	}
	return isTerminal(f), nil
}

// isTerminal reports whether f supports terminal attributes, not merely whether
// it is a character device: /dev/null is a character device but not a terminal.
func isTerminal(f *os.File) bool {
	return leafStdioHasTermios(f.Fd())
}

// leafWinsize is the kernel's terminal-size struct for TIOCGWINSZ. The field
// order and widths are the host ABI's, so it stays local to this file.
type leafWinsize struct {
	Row    uint16
	Col    uint16
	Xpixel uint16
	Ypixel uint16
}

// leafStdioSize answers `consolum:metire`: the terminal size of standard
// output as [columns, rows]. A non-terminal stdout or a host that cannot
// answer yields the degenerate [0, 0] instead of a fault, the Rust leaf's
// rule; any argument is InvalidArgument.
func leafStdioSize(args []interface{}) (interface{}, *LeafError) {
	if fault := leafStdioNoArgs(args); fault != nil {
		return nil, fault
	}
	columns, rows := leafStdioTerminalSize()
	return []interface{}{columns, rows}, nil
}

// leafStdioTerminalSize asks the kernel for the stdout window size. A failing
// ioctl leaves the zeroed struct untouched, which is the documented
// degenerate answer for a non-terminal stream.
func leafStdioTerminalSize() (int64, int64) {
	var size leafWinsize
	_, _, errno := syscall.Syscall(
		syscall.SYS_IOCTL,
		uintptr(1),
		uintptr(syscall.TIOCGWINSZ),
		uintptr(unsafe.Pointer(&size)),
	)
	if errno != 0 {
		return 0, 0
	}
	return int64(size.Col), int64(size.Row)
}

var leafStdioRawMu sync.Mutex
var leafStdioRawOriginal *syscall.Termios

// RestoreTTYMode restores stdin's saved pre-raw settings when generated main exits.
// Restoration is best-effort because this cleanup runs while unwinding or terminating.
func RestoreTTYMode() {
	_ = leafStdioSetRawMode(false)
}

// leafStdioRaw answers `consolum:raw`: non-terminal stdin is a successful no-op.
func leafStdioRaw(args []interface{}) (interface{}, *LeafError) {
	if len(args) != 1 {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	on, ok := args[0].(bool)
	if !ok {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	if !isTerminal(os.Stdin) {
		return nil, nil
	}
	if fault := leafStdioSetRawMode(on); fault != nil {
		return nil, fault
	}
	return nil, nil
}

// leafStdioKey answers `consolum:key` without waiting. Terminal escape sequences
// are intentionally delivered one byte at a time.
func leafStdioKey(args []interface{}) (interface{}, *LeafError) {
	if fault := leafStdioNoArgs(args); fault != nil {
		return nil, fault
	}
	if !isTerminal(os.Stdin) || !leafStdioInputReady() {
		return nil, nil
	}
	var one [1]byte
	n, err := syscall.Read(0, one[:])
	if err != nil || n == 0 {
		return nil, nil
	}
	return string(rune(one[0])), nil
}
