package rt

import (
	"io"
	"os"
)

// Go port of the write half of the shared stdio leaf
// (crates/faber-leaf/src/stdio.rs): `consolum:funde`, `consolum:dic`/`dicet`
// (raw stdout), and `consolum:mone`/`monet` (raw stderr). No route adds a
// newline; Norma owns line endings.
//
// The sinks are package variables so tests can capture output without
// touching the process's real streams. Production writes go to os.Stdout and
// os.Stderr; a File write is not buffered, and a buffered writer is flushed.

// leafStdout is the standard-output sink for the write routes.
var leafStdout io.Writer = os.Stdout

// leafStderr is the standard-error sink for the warning route.
var leafStderr io.Writer = os.Stderr

func init() {
	registerLeaf("consolum:funde", leafStdioWriteBytes)
	registerLeaf("consolum:dic", leafStdioWritePartial)
	registerLeaf("consolum:dicet", leafStdioWritePartial)
	registerLeaf("consolum:mone", leafStdioWriteErr)
	registerLeaf("consolum:monet", leafStdioWriteErr)
}

// leafStdioWriteBytes answers `consolum:funde`: write the octeti payload to
// standard output. The payload is one []byte argument or one integer per byte.
func leafStdioWriteBytes(args []interface{}) (interface{}, *LeafError) {
	data, fault := leafStdioByteList(args)
	if fault != nil {
		return nil, fault
	}
	if fault := leafStdioWriteTo(leafStdout, data); fault != nil {
		return nil, fault
	}
	return nil, nil
}

// leafStdioWritePartial answers `consolum:dic`/`dicet`: msg with no newline.
func leafStdioWritePartial(args []interface{}) (interface{}, *LeafError) {
	msg, fault := leafArgString("consolum:dic", args, 0)
	if fault != nil {
		return nil, fault
	}
	if fault := leafStdioWriteTo(leafStdout, []byte(msg)); fault != nil {
		return nil, fault
	}
	return nil, nil
}

// leafStdioWriteErr answers `consolum:mone`/`monet`: msg with no newline on
// standard error.
func leafStdioWriteErr(args []interface{}) (interface{}, *LeafError) {
	msg, fault := leafArgString("consolum:mone", args, 0)
	if fault != nil {
		return nil, fault
	}
	if fault := leafStdioWriteTo(leafStderr, []byte(msg)); fault != nil {
		return nil, fault
	}
	return nil, nil
}

// leafStdioByteList reads a `consolum:funde` payload: a single []byte, or one
// integer per byte in 0..=255. Any other shape is InvalidArgument with an
// empty path, the Rust leaf's rule.
func leafStdioByteList(args []interface{}) ([]byte, *LeafError) {
	if len(args) == 0 {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	if len(args) == 1 {
		if data, ok := args[0].([]byte); ok {
			return data, nil
		}
	}
	data := make([]byte, 0, len(args))
	for _, arg := range args {
		value, fault := leafArgInt("consolum:funde", []interface{}{arg}, 0)
		if fault != nil || value < 0 || value > 255 {
			return nil, leafError(LeafKindInvalidArgument, "")
		}
		data = append(data, byte(value))
	}
	return data, nil
}

// leafStdioWriteTo writes data and flushes when the writer buffers. A write
// or flush failure becomes a leaf fault with an empty path.
func leafStdioWriteTo(w io.Writer, data []byte) *LeafError {
	if _, err := w.Write(data); err != nil {
		return leafErrorFromOS(err, "")
	}
	if flusher, ok := w.(interface{ Flush() error }); ok {
		if err := flusher.Flush(); err != nil {
			return leafErrorFromOS(err, "")
		}
	}
	return nil
}
